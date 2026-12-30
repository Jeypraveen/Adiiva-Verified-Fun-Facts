"""Offline tests for production-hardening features: Turso retry, idempotent recall, security headers,
request IDs, /metrics, the HTML playground, and 503 + quota refund on upstream /generate failure."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.config import Settings
from src.db import LocalSQLiteBackend, TursoHTTPBackend
from src.models import CheckVerdict, EvidenceSnippet, FactCandidateRecord, SevenChecks
from src.playground import PLAYGROUND_HTML


def _candidate(topic: str, text: str) -> FactCandidateRecord:
    ok = CheckVerdict(passed=True)
    return FactCandidateRecord(
        run_id="run_hard01",
        topic_query=topic,
        resolved_topic=topic.title(),
        entity_kind="general",
        wikidata_qid="Q9",
        fact_text=text,
        decision="kept",
        rank=1,
        checks=SevenChecks(true=ok, safe=ok, fun=ok, fits_the_age=ok, clear_on_its_own=ok, neutral=ok, new=ok),
        min_age=7,
        safety_level="strict",
        fun_score=4,
        evidence=[
            EvidenceSnippet(
                snippet_id="S1",
                source_url="https://en.wikipedia.org/wiki/Test",
                source_title=topic,
                revision_or_qid="enwiki_rev:1",
                quote=text,
            )
        ],
        direct_cost_usd=0.0001,
        allocated_cost_per_kept_usd=0.0001,
        generator_model="openai/gpt-oss-20b",
        verifier_model="openai/gpt-oss-120b",
    )


class _NeverCalledPipeline:
    def run_topic(self, *a, **k):  # type: ignore[no-untyped-def]
        raise AssertionError("pipeline must not run")


class _UpstreamDownPipeline:
    def __init__(self) -> None:
        self.calls = 0

    def run_topic(self, *a, **k):  # type: ignore[no-untyped-def]
        self.calls += 1
        raise RuntimeError("Groq request failed: https://secret.example/internal")


def _ok_pipeline_body() -> dict:
    return {
        "results": [
            {
                "type": "ok",
                "response": {
                    "type": "execute",
                    "result": {"cols": [{"name": "x"}], "rows": [[{"type": "integer", "value": "1"}]]},
                },
            },
            {"type": "ok", "response": {"type": "close"}},
        ]
    }


def test_turso_retries_once_on_stale_socket_and_transient_503_but_not_forever() -> None:
    # 1. Stale keep-alive socket (ConnectError) then success -> transparently retried once
    calls = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("stale socket", request=request)
        return httpx.Response(200, json=_ok_pipeline_body())

    b1 = TursoHTTPBackend("https://db.example.turso.io", "tok_secret_value", http_client=httpx.Client(transport=httpx.MockTransport(flaky)))
    assert b1.query_all("SELECT 1 AS x") == [{"x": 1}]
    assert calls["n"] == 2

    # 2. Transient 503 then success -> retried once
    seq = iter([503, 200])

    def flaky_503(request: httpx.Request) -> httpx.Response:
        code = next(seq)
        return httpx.Response(code, json=_ok_pipeline_body() if code == 200 else {})

    b2 = TursoHTTPBackend("https://db.example.turso.io", "tok_secret_value", http_client=httpx.Client(transport=httpx.MockTransport(flaky_503)))
    assert b2.query_all("SELECT 1 AS x") == [{"x": 1}]

    # 3. Persistent failure -> exactly 2 attempts, then a clean RuntimeError with the token scrubbed
    calls3 = {"n": 0}

    def always_down(request: httpx.Request) -> httpx.Response:
        calls3["n"] += 1
        raise httpx.ConnectError("down tok_secret_value", request=request)

    b3 = TursoHTTPBackend("https://db.example.turso.io", "tok_secret_value", http_client=httpx.Client(transport=httpx.MockTransport(always_down)))
    with pytest.raises(RuntimeError) as exc_info:
        b3.query_all("SELECT 1 AS x")
    assert calls3["n"] == 2
    assert "tok_secret_value" not in str(exc_info.value)


def test_recall_is_idempotent_and_never_duplicates_audit_rows(tmp_path: Path) -> None:
    backend = LocalSQLiteBackend(tmp_path / "idem.db")
    backend.init_schema()
    app = create_app(
        settings=Settings(admin_api_key="admin_secret_x", sqlite_db_path=tmp_path / "idem.db"),
        backend=backend,
        pipeline=_NeverCalledPipeline(),  # type: ignore[arg-type]
        auto_seed=False,
        use_embeddings_for_ingest_dedupe=False,
    )
    headers = {"X-Admin-Key": "admin_secret_x"}
    try:
        with TestClient(app) as client:
            r = client.post("/catalogue/ingest", json=_candidate("koala", "Koalas sleep up to twenty hours a day.").model_dump(), headers=headers)
            fact_id = r.json()["fact_id"]

            first = client.post(f"/facts/{fact_id}/recall", json={"reason": "First recall reason"}, headers=headers).json()
            second = client.post(f"/facts/{fact_id}/recall", json={"reason": "Retry after timeout"}, headers=headers).json()

            assert first["already_recalled"] is False
            assert second["already_recalled"] is True
            assert second["recall_id"] == first["recall_id"]
            assert second["reason"] == "First recall reason"
            audit = client.get(f"/facts/{fact_id}/audit").json()
            assert len(audit["recalls"]) == 1
    finally:
        backend.close()


def test_security_headers_request_id_playground_and_metrics(tmp_path: Path) -> None:
    backend = LocalSQLiteBackend(tmp_path / "hdr.db")
    backend.init_schema()
    app = create_app(
        settings=Settings(admin_api_key="admin_secret_x", sqlite_db_path=tmp_path / "hdr.db"),
        backend=backend,
        pipeline=_NeverCalledPipeline(),  # type: ignore[arg-type]
        auto_seed=True,
        use_embeddings_for_ingest_dedupe=False,
    )
    try:
        with TestClient(app) as client:
            r = client.get("/healthz")
            assert r.headers["x-content-type-options"] == "nosniff"
            assert r.headers["x-frame-options"] == "DENY"
            assert len(r.headers["x-request-id"]) >= 8

            # A safe caller-supplied id is echoed; an unsafe one (header-injection attempt) is replaced
            assert client.get("/healthz", headers={"X-Request-ID": "trace-abc12345"}).headers["x-request-id"] == "trace-abc12345"
            assert client.get("/healthz", headers={"X-Request-ID": "bad id with spaces!"}).headers["x-request-id"] != "bad id with spaces!"

            # Playground is public HTML and renders API text only via textContent
            page = client.get("/")
            assert page.status_code == 200 and "text/html" in page.headers["content-type"]
            assert "Playground" in page.text
            assert "innerHTML" not in PLAYGROUND_HTML

            # /metrics reflects one hit and one miss
            client.get("/fetch", params={"topic": "octopus", "reader_id": "m1"})
            client.get("/fetch", params={"topic": "dog", "reader_id": "m1"})
            m = client.get("/metrics").json()
            assert m["fetch"]["total"] == 2 and m["fetch"]["hits"] == 1 and m["fetch"]["misses"] == 1
            assert m["fetch"]["server_latency_ms"]["p99"] >= 0.0
    finally:
        backend.close()


def test_generate_upstream_failure_returns_503_and_refunds_quota(tmp_path: Path) -> None:
    backend = LocalSQLiteBackend(tmp_path / "fail.db")
    backend.init_schema()
    pipe = _UpstreamDownPipeline()
    app = create_app(
        settings=Settings(
            admin_api_key="admin_secret_x",
            reviewer_api_key="reviewer_secret_x",
            reviewer_max_generates_per_hour=1,
            reviewer_max_generates_per_day=5,
            sqlite_db_path=tmp_path / "fail.db",
        ),
        backend=backend,
        pipeline=pipe,  # type: ignore[arg-type]
        auto_seed=False,
        use_embeddings_for_ingest_dedupe=False,
    )
    headers = {"X-Reviewer-Key": "reviewer_secret_x"}
    try:
        with TestClient(app) as client:
            r1 = client.post("/generate", json={"topic": "axolotl"}, headers=headers)
            assert r1.status_code == 503
            assert "secret.example" not in r1.text  # internal error text is not leaked
            # Hourly cap is 1: if the failed call had consumed the slot this would be 429, not 503
            r2 = client.post("/generate", json={"topic": "axolotl"}, headers=headers)
            assert r2.status_code == 503
            assert pipe.calls == 2
            assert client.get("/metrics").json()["generate"]["upstream_failures_quota_refunded"] == 2
    finally:
        backend.close()
