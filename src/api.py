"""FastAPI application exposing Part 1 (protected /generate) and Part 2 (/fetch, /recall, /audit).

Key architectural rules:
- GET /fetch NEVER calls an LLM, NEVER queries Wikipedia/Wikidata, NEVER loads
  the ONNX embedding model, and requires NO authentication.
- Admin-only mutations (POST /catalogue/ingest, POST /facts/{id}/recall) require
  a valid X-Admin-Key matching ADMIN_API_KEY; REVIEWER_API_KEY is strictly rejected.
- POST /generate accepts either REVIEWER_API_KEY (via X-Reviewer-Key / X-API-Key /
  X-Admin-Key) or ADMIN_API_KEY (via X-Admin-Key), returns cached/catalogued topics
  immediately with zero LLM calls, caps topic length, and enforces per-key hourly/daily
  limits plus a global sliding-window burst cap with explicit reset timestamps on 429.
  If an upstream call (Wikipedia/Groq) fails, the caller gets a clean 503 and the quota
  slot is refunded.
- Every response carries X-Request-ID (for tracing) and basic security headers.
"""

from __future__ import annotations

from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import math
import re
import secrets
import threading
import time
import uuid
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from src.catalogue import (
    AgeBand,
    CatalogueService,
    FetchResponse,
    Strictness,
    create_database_backend,
)
from src.config import PROJECT_ROOT, Settings
from src.db import DatabaseBackend
from src.matcher import normalize_alias_key, strip_conversational_query_filler
from src.metrics import RuntimeMetrics
from src.models import FactCandidateRecord, TopicRunResult
from src.pipeline import FactPipeline
from src.playground import PLAYGROUND_HTML

MAX_GENERATE_TOPIC_LENGTH = 80
_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


class SecurityHeadersMiddleware:
    """Pure-ASGI middleware (negligible overhead on the hot /fetch path).

    Adds X-Request-ID (re-uses a caller-supplied safe id, else generates one) plus basic
    hardening headers to every HTTP response.
    """

    def __init__(self, app) -> None:  # type: ignore[no-untyped-def]
        self.app = app

    async def __call__(self, scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = ""
        for name, value in scope.get("headers", []):
            if name == b"x-request-id":
                incoming = value.decode("latin-1")
                break
        request_id = incoming if _SAFE_REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex

        async def send_with_headers(message) -> None:  # type: ignore[no-untyped-def]
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.extend(
                    [
                        (b"x-request-id", request_id.encode("latin-1")),
                        (b"x-content-type-options", b"nosniff"),
                        (b"x-frame-options", b"DENY"),
                        (b"referrer-policy", b"no-referrer"),
                    ]
                )
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


class RecallRequest(BaseModel):
    reason: str = Field(..., min_length=3, max_length=500)


class GenerateRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=MAX_GENERATE_TOPIC_LENGTH)
    ingest: bool = True

    @field_validator("topic")
    @classmethod
    def _strip_and_require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Topic must not be blank.")
        if len(cleaned) > MAX_GENERATE_TOPIC_LENGTH:
            raise ValueError(f"Topic must be at most {MAX_GENERATE_TOPIC_LENGTH} characters.")
        return cleaned


def _format_reset_detail(
    label: str,
    limit: int,
    unit: str,
    window_sec: float,
    oldest_monotonic: float,
    now_monotonic: float,
) -> tuple[str, int]:
    retry_sec = max(1, int(math.ceil(window_sec - (now_monotonic - oldest_monotonic))))
    reset_iso = datetime.fromtimestamp(time.time() + retry_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    msg = f"{label} reached ({limit}/{unit}). Resets in {retry_sec}s at {reset_iso}."
    return msg, retry_sec


def create_app(
    *,
    settings: Settings | None = None,
    backend: DatabaseBackend | None = None,
    backend_kind: str = "sqlite",
    pipeline: FactPipeline | None = None,
    auto_seed: bool = True,
    use_embeddings_for_ingest_dedupe: bool = True,
    max_generates_per_minute: int = 5,
    per_key_max_per_hour: int | None = None,
    per_key_max_per_day: int | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    hourly_cap = per_key_max_per_hour if per_key_max_per_hour is not None else cfg.reviewer_max_generates_per_hour
    daily_cap = per_key_max_per_day if per_key_max_per_day is not None else cfg.reviewer_max_generates_per_day

    owns_backend = backend is None
    db_backend, detected_kind = (
        (backend, backend_kind) if backend is not None else create_database_backend(cfg)
    )
    catalogue = CatalogueService(
        db_backend,
        backend_kind=detected_kind,
        use_embeddings_for_ingest_dedupe=use_embeddings_for_ingest_dedupe,
    )

    rate_lock = threading.Lock()
    inflight_lock = threading.Lock()
    inflight_topics: dict[str, dict[str, object]] = {}
    metrics = RuntimeMetrics()
    gen_timestamps: deque[float] = deque()
    per_key_hour_timestamps: dict[str, deque[float]] = {}
    per_key_day_timestamps: dict[str, deque[float]] = {}
    lazy_pipeline_holder: list[FactPipeline] = [pipeline] if pipeline is not None else []

    def get_pipeline() -> FactPipeline:
        if not lazy_pipeline_holder:
            lazy_pipeline_holder.append(FactPipeline(settings=cfg))
        return lazy_pipeline_holder[0]

    def _safe_digest_eq(provided: str | None, expected: str | None) -> bool:
        if not provided or not expected:
            return False
        return secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))

    def verify_admin_key(
        x_admin_key: str | None = Header(default=None),
    ) -> None:
        """Strictly enforce ADMIN_API_KEY; REVIEWER_API_KEY and non-ASCII invalid keys return 401."""
        if not _safe_digest_eq(x_admin_key, cfg.admin_api_key):
            raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Key header.")

    def verify_generate_key(
        x_reviewer_key: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
        x_admin_key: str | None = Header(default=None),
    ) -> str:
        """Accept REVIEWER_API_KEY or ADMIN_API_KEY for POST /generate and return a hashed key bucket ID."""
        if _safe_digest_eq(x_admin_key, cfg.admin_api_key) and x_admin_key is not None:
            digest = hashlib.sha256(f"admin:{x_admin_key}".encode("utf-8")).hexdigest()[:16]
            return f"admin:{digest}"

        candidate_rev = x_reviewer_key or x_api_key or x_admin_key
        if _safe_digest_eq(candidate_rev, cfg.reviewer_api_key) and candidate_rev is not None:
            digest = hashlib.sha256(f"reviewer:{candidate_rev}".encode("utf-8")).hexdigest()[:16]
            return f"reviewer:{digest}"

        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key for POST /generate. Supply X-Reviewer-Key (or X-Admin-Key).",
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if auto_seed:
            catalogue.seed_from_jsonl(
                PROJECT_ROOT / "samples" / "ten_topics.jsonl",
                PROJECT_ROOT / "samples" / "wikidata_aliases.json",
            )
            # Runs unconditionally: seed_from_jsonl() no-ops once facts exist, so aliases added
            # after the first deploy would otherwise never reach a populated database.
            catalogue.sync_wikidata_aliases(PROJECT_ROOT / "samples" / "wikidata_aliases.json")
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
    app.add_middleware(SecurityHeadersMiddleware)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def playground() -> HTMLResponse:
        """Zero-dependency HTML playground (no LLM, no DB) for reviewers and the demo video."""
        return HTMLResponse(PLAYGROUND_HTML)

    @app.get("/metrics")
    def get_metrics() -> dict[str, object]:
        return {**metrics.snapshot(), **catalogue.stats()}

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
        result = catalogue.fetch_facts(
            topic=topic,
            reader_id=reader_id,
            age=age,
            age_band=age_band,
            strictness=strictness,
            sense=sense,
            limit=limit,
        )
        metrics.record_fetch(result.hit, result.server_latency_ms)
        return result

    @app.get("/facts/{fact_id}/audit")
    def audit_fact(fact_id: str) -> dict[str, object]:
        try:
            return catalogue.get_fact_audit(fact_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

    @app.get("/audit/candidates", dependencies=[Depends(verify_generate_key)])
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
        # 1. Hold immediately if cited snippet_id/source_url belongs to a recalled fact
        was_held, hold_reason, _ = catalogue.hold_if_cites_recalled_evidence_precheck(record)
        if was_held:
            raise HTTPException(status_code=409, detail=hold_reason or "Held: cites recalled evidence.")

        # 2. Ignore caller-supplied quotes & check flags: fetch authoritative evidence on server
        #    and run the server LLM verifier; fail closed on any error or incomplete verdict.
        try:
            pipe = get_pipeline()
            verify_fn = getattr(pipe, "verify_ingest_candidate", None)
            if not callable(verify_fn):
                raise RuntimeError("Server verification pipeline is not configured.")
            ok, server_record, fail_reason = verify_fn(record, existing_facts=())
        except Exception:
            catalogue.record_failed_ingest_audit(
                record,
                reason="ingest_failed_closed: Server evidence retrieval or LLM verification unavailable.",
            )
            raise HTTPException(
                status_code=409,
                detail="Ingest failed closed: server could not fetch authoritative evidence and verify candidate.",
            ) from None

        if not ok:
            catalogue.ingest_candidate(server_record)
            raise HTTPException(status_code=409, detail=fail_reason or "Candidate failed server verification.")

        accepted, reason, fact_id = catalogue.ingest_candidate(server_record)
        if not accepted:
            raise HTTPException(status_code=409, detail=reason or "Candidate refused by catalogue.")
        return {"accepted": True, "fact_id": fact_id}

    @app.post("/generate", response_model=TopicRunResult)
    def generate_topic(
        req: GenerateRequest,
        key_bucket: str = Depends(verify_generate_key),
    ) -> TopicRunResult:
        # 1. Cached / already-catalogued topics return immediately without calling the LLM or spending quota
        cached = catalogue.get_cached_topic_run(req.topic)
        if cached is not None:
            metrics.record_generate("cached")
            return cached

        # 2. Singleflight per-topic coalescing: concurrent /generate requests for the same topic
        #    share one pipeline run and consume only ONE quota slot.
        flight_key = normalize_alias_key(strip_conversational_query_filler(req.topic)) or req.topic.lower()
        with inflight_lock:
            existing_flight = inflight_topics.get(flight_key)
            if existing_flight is None:
                flight_state: dict[str, object] = {"event": threading.Event(), "result": None, "failed": False}
                inflight_topics[flight_key] = flight_state
                is_leader = True
            else:
                flight_state = existing_flight
                is_leader = False

        if not is_leader:
            ev: threading.Event = flight_state["event"]  # type: ignore[assignment]
            ev.wait(timeout=150.0)
            if flight_state.get("result") is not None:
                metrics.record_generate("cached")
                return flight_state["result"]  # type: ignore[return-value]
            if flight_state.get("http_exc") is not None:
                raise flight_state["http_exc"]  # type: ignore[misc]
            raise HTTPException(
                status_code=503,
                detail="Upstream data/LLM provider temporarily unavailable. Your quota was not consumed; retry shortly.",
                headers={"Retry-After": "30"},
            )

        now = 0.0
        try:
            # Re-check durable cache in case another leader finished right before we took inflight_lock
            cached_recheck = catalogue.get_cached_topic_run(req.topic)
            if cached_recheck is not None:
                flight_state["result"] = cached_recheck
                metrics.record_generate("cached")
                return cached_recheck

            # 3. Enforce strict per-key hourly/daily caps + global per-minute sliding window before calling Groq
            with rate_lock:
                now = time.monotonic()
                q_hr = per_key_hour_timestamps.setdefault(key_bucket, deque())
                while q_hr and (now - q_hr[0]) > 3600.0:
                    q_hr.popleft()
                if len(q_hr) >= hourly_cap:
                    msg, retry_sec = _format_reset_detail(
                        "Per-key hourly generation limit", hourly_cap, "hour", 3600.0, q_hr[0], now
                    )
                    metrics.record_generate("rate_limited")
                    exc_429 = HTTPException(status_code=429, detail=msg, headers={"Retry-After": str(retry_sec)})
                    flight_state["http_exc"] = exc_429
                    raise exc_429

                q_day = per_key_day_timestamps.setdefault(key_bucket, deque())
                while q_day and (now - q_day[0]) > 86400.0:
                    q_day.popleft()
                if len(q_day) >= daily_cap:
                    msg, retry_sec = _format_reset_detail(
                        "Per-key daily generation limit", daily_cap, "day", 86400.0, q_day[0], now
                    )
                    metrics.record_generate("rate_limited")
                    exc_429 = HTTPException(status_code=429, detail=msg, headers={"Retry-After": str(retry_sec)})
                    flight_state["http_exc"] = exc_429
                    raise exc_429

                while gen_timestamps and (now - gen_timestamps[0]) > 60.0:
                    gen_timestamps.popleft()
                if len(gen_timestamps) >= max_generates_per_minute:
                    msg, retry_sec = _format_reset_detail(
                        "Generation sliding-window rate cap", max_generates_per_minute, "minute", 60.0, gen_timestamps[0], now
                    )
                    metrics.record_generate("rate_limited")
                    exc_429 = HTTPException(status_code=429, detail=msg, headers={"Retry-After": str(retry_sec)})
                    flight_state["http_exc"] = exc_429
                    raise exc_429

                q_hr.append(now)
                q_day.append(now)
                gen_timestamps.append(now)

            try:
                pipe = get_pipeline()
                snap = catalogue._get_l1()
                m_res = snap.matcher.match(req.topic)
                topic_facts: list[str] = []
                if m_res.matched_topic_ids and m_res.match_strategy in ("exact_alias", "stemmed_alias"):
                    for tid in m_res.matched_topic_ids:
                        topic_facts.extend(f["fact_text"] for f in catalogue.get_active_facts_for_topic(tid))
                res = pipe.run_topic(
                    req.topic,
                    catalogue_existing_facts=topic_facts,
                    dedupe_scope="catalogue" if topic_facts else "batch_only",
                )
            except (RuntimeError, httpx.HTTPError, OSError):
                with rate_lock:
                    for q in (per_key_hour_timestamps[key_bucket], per_key_day_timestamps[key_bucket], gen_timestamps):
                        try:
                            q.remove(now)
                        except ValueError:
                            pass
                metrics.record_generate("failed")
                flight_state["failed"] = True
                raise HTTPException(
                    status_code=503,
                    detail="Upstream data/LLM provider temporarily unavailable. Your quota was not consumed; retry shortly.",
                    headers={"Retry-After": "30"},
                ) from None

            if req.ingest:
                active_kept: list[FactCandidateRecord] = []
                for k in res.kept_facts:
                    accepted, reason, _ = catalogue.ingest_candidate(k)
                    if accepted:
                        active_kept.append(k)
                    else:
                        held_copy = k.model_copy(
                            update={
                                "decision": "rejected",
                                "rank": None,
                                "rejection_reasons": [reason or "Held or refused by catalogue."],
                            }
                        )
                        res.rejected_candidates.append(held_copy)
                for rank_i, ak in enumerate(active_kept, start=1):
                    ak.rank = rank_i
                res.kept_facts = active_kept
                for rej in res.rejected_candidates:
                    if not any(r.startswith("Held:") for r in rej.rejection_reasons):
                        catalogue.ingest_candidate(rej)
            flight_state["result"] = res
            metrics.record_generate("live")
            return res
        finally:
            with inflight_lock:
                inflight_topics.pop(flight_key, None)
            leader_ev: threading.Event = flight_state["event"]  # type: ignore[assignment]
            leader_ev.set()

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
