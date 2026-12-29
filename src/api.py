"""FastAPI application exposing Part 1 (protected /generate) and Part 2 (/fetch, /recall, /audit).

Key architectural rules:
- GET /fetch NEVER calls an LLM, NEVER queries Wikipedia/Wikidata, and NEVER loads
  the ONNX embedding model.
- Write/LLM endpoints (POST /generate, POST /catalogue/ingest, POST /facts/{id}/recall)
  require X-Admin-Key (when ADMIN_API_KEY is configured) and enforce a sliding-window
  generation rate cap so public visitors cannot exhaust free LLM quotas.
"""

from __future__ import annotations

from collections import deque
from contextlib import asynccontextmanager
import time
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from src.catalogue import (
    AgeBand,
    CatalogueService,
    FetchResponse,
    Strictness,
    create_database_backend,
)
from src.config import PROJECT_ROOT, Settings
from src.db import DatabaseBackend
from src.models import FactCandidateRecord, TopicRunResult
from src.pipeline import FactPipeline


class RecallRequest(BaseModel):
    reason: str = Field(..., min_length=3, max_length=500)


class GenerateRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=120)
    ingest: bool = True


def create_app(
    *,
    settings: Settings | None = None,
    backend: DatabaseBackend | None = None,
    backend_kind: str = "sqlite",
    pipeline: FactPipeline | None = None,
    auto_seed: bool = True,
    use_embeddings_for_ingest_dedupe: bool = True,
    max_generates_per_minute: int = 5,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    owns_backend = backend is None
    db_backend, detected_kind = (
        (backend, backend_kind) if backend is not None else create_database_backend(cfg)
    )
    catalogue = CatalogueService(
        db_backend,
        backend_kind=detected_kind,
        use_embeddings_for_ingest_dedupe=use_embeddings_for_ingest_dedupe,
    )
    gen_timestamps: deque[float] = deque()
    lazy_pipeline_holder: list[FactPipeline] = [pipeline] if pipeline is not None else []

    def get_pipeline() -> FactPipeline:
        if not lazy_pipeline_holder:
            lazy_pipeline_holder.append(FactPipeline(settings=cfg))
        return lazy_pipeline_holder[0]

    def verify_admin_key(x_admin_key: Annotated[str | None, Header()] = None) -> None:
        expected = cfg.admin_api_key
        if expected and x_admin_key != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Key header.")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if auto_seed:
            catalogue.seed_from_jsonl(
                PROJECT_ROOT / "samples" / "ten_topics.jsonl",
                PROJECT_ROOT / "samples" / "wikidata_aliases.json",
            )
        catalogue.warm_cache()
        yield
        if owns_backend:
            db_backend.close()

    app = FastAPI(
        title="Verified Fun Facts Catalogue API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.catalogue = catalogue

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        return {"status": "ok", **catalogue.stats()}

    @app.get("/fetch", response_model=FetchResponse)
    def fetch(
        topic: Annotated[str, Query(min_length=1, max_length=120)],
        reader_id: Annotated[str, Query(min_length=1, max_length=120)],
        age: Annotated[int | None, Query(ge=6, le=12)] = None,
        age_band: AgeBand = "6-12",
        strictness: Strictness = "standard",
        sense: Annotated[str | None, Query(max_length=60)] = None,
        limit: Annotated[int, Query(ge=1, le=10)] = 5,
    ) -> FetchResponse:
        return catalogue.fetch_facts(
            topic=topic,
            reader_id=reader_id,
            age=age,
            age_band=age_band,
            strictness=strictness,
            sense=sense,
            limit=limit,
        )

    @app.get("/facts/{fact_id}/audit")
    def audit_fact(fact_id: str) -> dict[str, object]:
        try:
            return catalogue.get_fact_audit(fact_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

    @app.get("/audit/candidates")
    def list_audits(
        topic_query: str | None = None,
        decision: str | None = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> dict[str, object]:
        records = catalogue.list_candidate_audits(
            topic_query=topic_query,
            decision=decision,
            limit=limit,
        )
        return {"count": len(records), "records": records}

    @app.post("/facts/{fact_id}/recall", dependencies=[Depends(verify_admin_key)])
    def recall_fact(fact_id: str, req: RecallRequest) -> dict[str, object]:
        try:
            return catalogue.recall_fact(fact_id, req.reason)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/catalogue/ingest", dependencies=[Depends(verify_admin_key)])
    def ingest_candidate(record: FactCandidateRecord) -> dict[str, object]:
        accepted, reason, fact_id = catalogue.ingest_candidate(record)
        if not accepted:
            raise HTTPException(status_code=409, detail=reason or "Candidate refused by catalogue.")
        return {"accepted": True, "fact_id": fact_id}

    @app.post("/generate", response_model=TopicRunResult, dependencies=[Depends(verify_admin_key)])
    def generate_topic(req: GenerateRequest) -> TopicRunResult:
        now = time.monotonic()
        while gen_timestamps and (now - gen_timestamps[0]) > 60.0:
            gen_timestamps.popleft()
        if len(gen_timestamps) >= max_generates_per_minute:
            raise HTTPException(
                status_code=429,
                detail="Generation endpoint rate cap reached; try again in 60 seconds.",
            )
        gen_timestamps.append(now)

        pipe = get_pipeline()
        existing_rows = catalogue.db.query_all("SELECT fact_text FROM facts WHERE status = 'active'")
        res = pipe.run_topic(
            req.topic,
            catalogue_existing_facts=[r["fact_text"] for r in existing_rows],
            dedupe_scope="catalogue",
        )
        if req.ingest:
            for k in res.kept_facts:
                catalogue.ingest_candidate(k)
            for rej in res.rejected_candidates:
                catalogue.ingest_candidate(rej)
        return res

    return app


class _LazyASGIApp:
    """Defers default app/DB initialization until first ASGI request or lifespan startup."""

    def __init__(self) -> None:
        self._app: FastAPI | None = None

    async def __call__(self, scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        if self._app is None:
            self._app = create_app()
        await self._app(scope, receive, send)


def build_default_app() -> FastAPI:
    return create_app()


app = _LazyASGIApp()
