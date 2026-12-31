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
    from src.models import CallCostRecord, ResolvedTopicSense
    from src.pipeline import FactPipeline

    class _KoalaRetriever:
        def resolve_topic(self, _: str) -> list[ResolvedTopicSense]:
            return [
                ResolvedTopicSense(
                    raw_query="koala",
                    canonical_title="Koala",
                    aliases=["koala", "koalas"],
                    snippets=[
                        EvidenceSnippet(
                            snippet_id="S1",
                            source_url="https://en.wikipedia.org/wiki/Koala",
                            source_title="Koala",
                            revision_or_qid="enwiki_rev:1",
                            quote="Koalas sleep up to twenty hours a day.",
                        )
                    ],
                )
            ]

    class _KoalaVerifier:
        def complete_json(self, *, model: str, ledger: list[CallCostRecord], **_: object) -> dict:
            ledger.append(CallCostRecord(stage="verify", provider="groq", model=model, total_tokens=50, succeeded=True))
            return {"verdicts": [{"index": 0, "failed": {}, "min_age": 7, "safety_level": "strict", "fun_score": 4}]}

    backend = LocalSQLiteBackend(tmp_path / "idem.db")
    backend.init_schema()
    cfg = Settings(admin_api_key="admin_secret_x", sqlite_db_path=tmp_path / "idem.db", cache_dir=tmp_path)
    pipe = FactPipeline(
        settings=cfg,
        retriever=_KoalaRetriever(),  # type: ignore[arg-type]
        llm_client=_KoalaVerifier(),  # type: ignore[arg-type]
        use_embeddings_for_dedupe=False,
    )
    app = create_app(
        settings=cfg,
        backend=backend,
        pipeline=pipe,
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


def test_turso_conditional_batch_rolls_back_on_middle_statement_failure() -> None:
    import json
    import sqlite3

    mem_conn = sqlite3.connect(":memory:", isolation_level=None)
    mem_conn.execute("CREATE TABLE items (id TEXT PRIMARY KEY, val TEXT NOT NULL)")

    def eval_cond(cond: dict | None, step_ok: dict[int, bool]) -> bool:
        if cond is None:
            return True
        ctype = cond["type"]
        if ctype == "ok":
            return step_ok.get(int(cond["step"]), False)
        if ctype == "not":
            return not eval_cond(cond["cond"], step_ok)
        if ctype == "and":
            return all(eval_cond(c, step_ok) for c in cond["conds"])
        if ctype == "or":
            return any(eval_cond(c, step_ok) for c in cond["conds"])
        raise AssertionError(f"Unsupported Hrana condition: {cond}")

    executed_sqls: list[str] = []

    def hrana_mock(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        out_results = []
        for req in payload["requests"]:
            if req["type"] == "close":
                out_results.append({"type": "ok", "response": {"type": "close"}})
                continue
            assert req["type"] == "batch", "execute_batch must use Hrana conditional batching"
            steps = req["batch"]["steps"]
            step_results = []
            step_errors = []
            step_ok: dict[int, bool] = {}
            for idx, step in enumerate(steps):
                if not eval_cond(step.get("condition"), step_ok):
                    step_results.append(None)
                    step_errors.append(None)
                    step_ok[idx] = False
                    continue
                sql = step["stmt"]["sql"]
                args = [a.get("value") for a in (step["stmt"].get("args") or [])]
                executed_sqls.append(sql)
                try:
                    mem_conn.execute(sql, args)
                    step_results.append({"cols": [], "rows": []})
                    step_errors.append(None)
                    step_ok[idx] = True
                except sqlite3.Error as exc:
                    step_results.append(None)
                    step_errors.append({"message": str(exc)})
                    step_ok[idx] = False
            out_results.append(
                {
                    "type": "ok",
                    "response": {"type": "batch", "result": {"step_results": step_results, "step_errors": step_errors}},
                }
            )
        return httpx.Response(200, json={"results": out_results})

    turso = TursoHTTPBackend(
        "https://db.example.turso.io",
        "tok_secret_value",
        http_client=httpx.Client(transport=httpx.MockTransport(hrana_mock)),
    )

    # Statement 1 inserts 'k1'; statement 2 violates UNIQUE('k1'); statement 3 must be skipped and ROLLBACK must run!
    with pytest.raises(RuntimeError, match="rolled back"):
        turso.execute_batch(
            [
                ("INSERT INTO items (id, val) VALUES (?, ?)", ["k1", "first"]),
                ("INSERT INTO items (id, val) VALUES (?, ?)", ["k1", "duplicate_boom"]),
                ("INSERT INTO items (id, val) VALUES (?, ?)", ["k2", "third_should_never_run"]),
            ]
        )

    assert "ROLLBACK" in executed_sqls
    assert "COMMIT" not in executed_sqls
    remaining = mem_conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    assert remaining == 0, f"Expected 0 rows after rollback, found {remaining}"
    mem_conn.close()


def test_atomic_reader_seen_claim_refills_and_never_repeats_across_two_instances(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from src.catalogue import CatalogueService

    db_file = tmp_path / "shared_two_instances.db"
    b1 = LocalSQLiteBackend(db_file)
    b2 = LocalSQLiteBackend(db_file)
    b1.init_schema()
    b2.init_schema()

    cat1 = CatalogueService(b1, use_embeddings_for_ingest_dedupe=False)
    cat2 = CatalogueService(b2, use_embeddings_for_ingest_dedupe=False)
    try:
        for i in range(1, 9):
            accepted, _, _ = cat1.ingest_candidate(
                _candidate("koala", f"Koalas sleep in eucalyptus branches for {12 + i} hours on day {i}.")
            )
            assert accepted is True

        cat1.warm_cache()
        cat2.warm_cache()

        # Concurrent fetches across BOTH separate service instances for the SAME reader_id (limit=2 x 4 calls = 8 facts)
        def _fetch_from(inst: CatalogueService):
            return inst.fetch_facts(topic="koala", reader_id="shared_kid", limit=2)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_fetch_from, cat1 if i % 2 == 0 else cat2) for i in range(4)]
            responses = [f.result() for f in futs]

        served_ids = [f.fact_id for r in responses for f in r.facts]
        assert len(served_ids) == 8, f"Expected all 8 facts claimed with refill, got {len(served_ids)}"
        assert len(set(served_ids)) == 8, f"Duplicate fact served across instances/concurrency: {served_ids}"

        # 5th call on either instance returns all_seen
        after = cat2.fetch_facts(topic="koala", reader_id="shared_kid", limit=2)
        assert after.hit is False and after.miss_reason == "all_seen"
    finally:
        b1.close()
        b2.close()


def test_seeded_generate_completeness_zero_kept_unfrozen_non_ascii_auth_and_ingest_checks(tmp_path: Path) -> None:
    from src.models import TopicRunResult

    class ZeroKeptPipeline:
        def __init__(self) -> None:
            self.calls = 0

        def run_topic(self, topic_query: str, **_: object) -> TopicRunResult:
            self.calls += 1
            bad = _candidate(topic_query, f"{topic_query.title()} is an insect.")
            bad.decision = "rejected"
            bad.checks.fun = CheckVerdict(passed=False, reason="Bare taxonomic definition.")
            bad.rejection_reasons = ["fun: Bare taxonomic definition."]
            return TopicRunResult(
                run_id=f"run_zero_{self.calls}",
                topic_query=topic_query,
                resolved_senses=[topic_query.title()],
                kept_facts=[],
                rejected_candidates=[bad],
                total_cost_usd=0.00012,
            )

    db_file = tmp_path / "gen_edge.db"
    backend = LocalSQLiteBackend(db_file)
    backend.init_schema()
    zero_pipe = ZeroKeptPipeline()
    app = create_app(
        settings=Settings(
            admin_api_key="admin_secret_x",
            reviewer_api_key="reviewer_secret_x",
            reviewer_max_generates_per_hour=5,
            sqlite_db_path=db_file,
        ),
        backend=backend,
        pipeline=zero_pipe,  # type: ignore[arg-type]
        auto_seed=True,
        use_embeddings_for_ingest_dedupe=False,
    )
    rev_h = {"X-Reviewer-Key": "reviewer_secret_x"}
    adm_h = {"X-Admin-Key": "admin_secret_x"}
    try:
        with TestClient(app) as client:
            # 1. Seeded topic returns kept facts, stored rejected candidates, AND real cost (never 0/null)
            r_oct = client.post("/generate", json={"topic": "octopus"}, headers=rev_h)
            assert r_oct.status_code == 200
            d_oct = r_oct.json()
            assert d_oct["cached_result"] is True
            assert len(d_oct["kept_facts"]) >= 1
            assert len(d_oct["rejected_candidates"]) >= 1
            assert d_oct["total_cost_usd"] > 0.0
            assert d_oct["cost_per_1000_kept_usd"] is not None and d_oct["cost_per_1000_kept_usd"] > 0.0
            assert zero_pipe.calls == 0

            # 2. A topic with 0 kept facts (only rejections) is NOT cached forever
            r_z1 = client.post("/generate", json={"topic": "obscurebeetle"}, headers=rev_h)
            assert r_z1.status_code == 200 and r_z1.json()["cached_result"] is False
            r_z2 = client.post("/generate", json={"topic": "obscurebeetle"}, headers=rev_h)
            assert r_z2.status_code == 200 and r_z2.json()["cached_result"] is False
            assert zero_pipe.calls == 2

            # 3. Non-ASCII Latin-1 wire auth header returns clean 401 instead of TypeError in secrets.compare_digest
            r_utf = client.post(
                "/generate",
                json={"topic": "octopus"},
                headers={"X-Admin-Key": b"\xe9\xe0_non_ascii_key"},
            )
            assert r_utf.status_code == 401

            # 4. /catalogue/ingest enforces deterministic check rules even if caller marks checks passed=True
            forged = _candidate("koala", "Koalas " + ("very " * 40) + "long sentence over 140 chars.")
            r_forged = client.post("/catalogue/ingest", json=forged.model_dump(), headers=adm_h)
            assert r_forged.status_code == 409
    finally:
        backend.close()


def test_matcher_held_out_words_everyday_names_and_dropped_hermes(tmp_path: Path) -> None:
    from src.catalogue import CatalogueService
    from src.config import PROJECT_ROOT

    db = LocalSQLiteBackend(tmp_path / "match.db")
    db.init_schema()
    cat = CatalogueService(db, use_embeddings_for_ingest_dedupe=False)
    try:
        cat.seed_from_jsonl(
            PROJECT_ROOT / "samples" / "ten_topics.jsonl",
            PROJECT_ROOT / "samples" / "wikidata_aliases.json",
        )
        # Held-out uncatalogued English words & dropped 'hermes' alias MUST all miss cleanly
        held_out_misses = (
            "how", "cob", "cowl", "noon", "soon", "mercy", "hermes",
            "dog", "bat", "sun", "tiger", "bread", "cloud", "garden", "castle",
        )
        for word in held_out_misses:
            res = cat.fetch_facts(topic=word, reader_id="r_holdout", limit=1)
            assert res.hit is False, f"Uncatalogued word '{word}' falsely matched {res.matched_topic_ids}"

        # Everyday names / nicknames MUST hit
        expected_hits = [
            ("messi", "Lionel Messi"),
            ("leo messi", "Lionel Messi"),
            ("vinayaka", "Ganesha"),
            ("ganapati", "Ganesha"),
            ("cow", "Cattle"),
            ("quicksilver", "Mercury (element)"),
            ("gojira", "Godzilla"),
        ]
        for query, title in expected_hits:
            res = cat.fetch_facts(topic=query, reader_id=f"r_{query}", limit=1)
            assert res.hit is True, f"Everyday alias '{query}' missed"
            assert res.facts[0].topic_title == title
    finally:
        db.close()


def test_classifier_boundaries_multisection_sampling_unknown_verdict_keys_and_parse_token_logging(tmp_path: Path) -> None:
    from src.cache import DiskCache
    from src.checks import DedupeChecker, check_safe_rules
    from src.evidence import classify_entity_kind, split_into_evidence_sentences
    from src.llm_client import LLMClient
    from src.models import CallCostRecord, ResolvedTopicSense
    from src.pipeline import _is_complete_verdict_dict, evaluate_single_candidate

    # 1. Word-boundary entity classification ("Manganese" != manga, "Los Angeles" != angel)
    assert classify_entity_kind(
        claims={}, description="chemical element with symbol Mn (manganese)", is_ambiguous_sense=False, sentence_count=15
    ) == "general"
    assert classify_entity_kind(
        claims={}, description="city in California, United States", lead_text="Los Angeles is a city.", is_ambiguous_sense=False, sentence_count=15
    ) == "place"
    assert classify_entity_kind(
        claims={}, description="waterfall in Venezuela", lead_text="Angel Falls is a waterfall.", is_ambiguous_sense=False, sentence_count=15
    ) == "place"
    assert classify_entity_kind(
        claims={}, description="aerobatic flight demonstration squadron", lead_text="The Blue Angels fly jets.", is_ambiguous_sense=False, sentence_count=15
    ) == "general"
    assert classify_entity_kind(
        claims={}, description="marine perciform fish", lead_text="Angelfish live on coral reefs.", is_ambiguous_sense=False, sentence_count=15
    ) == "general"

    # 2. Multi-section sampling pulls from body sections, attaches [Section] + preceding sentence, and skips References/Honours
    article = (
        "Octopuses are soft-bodied marine molluscs that live in oceans worldwide.\n"
        "== Anatomy ==\n"
        "Octopuses have a closed circulatory system where blood stays inside vessels. "
        "An octopus has three hearts that pump blue copper-rich blood through its body.\n"
        "== Behaviour ==\n"
        "Some octopuses carry coconut shell halves across the sea floor to assemble a shelter.\n"
        "== Honours ==\n"
        "Award list entry 2020 that should be skipped from evidence sampling.\n"
        "== References ==\n"
        "Smith 2020 journal reference entry that should be skipped completely.\n"
    )
    sents = split_into_evidence_sentences(article, max_sentences=10)
    assert any("[Anatomy]" in s and "closed circulatory system" in s and "three hearts" in s for s in sents)
    assert any("[Behaviour]" in s and "coconut shell" in s for s in sents)
    assert not any("Award list entry" in s for s in sents)
    assert not any("Smith 2020" in s for s in sents)

    # 3. Unknown check keys in verifier verdict fail closed, and min_age=6 is reachable
    assert _is_complete_verdict_dict({"index": 0, "failed": {"accuracy": "wrong"}}) is False
    sense = ResolvedTopicSense(
        raw_query="octopus",
        canonical_title="Octopus",
        entity_kind="general",
        snippets=[
            EvidenceSnippet(
                snippet_id="S1",
                source_url="https://en.wikipedia.org/wiki/Octopus",
                source_title="Octopus",
                revision_or_qid="enwiki_rev:1",
                quote="Octopuses have three hearts.",
            )
        ],
    )
    checks_bad, _, _, _ = evaluate_single_candidate(
        fact_text="Octopuses have three hearts.",
        cited_ids=["S1"],
        sense=sense,
        llm_verdict={"failed": {"accuracy": "wrong"}, "min_age": 6, "safety_level": "strict", "fun_score": 5},
        dedupe=DedupeChecker(use_embeddings=False),
    )
    assert checks_bad.true.passed is False and "verifier_malformed_keys" in (checks_bad.true.reason or "")

    checks_age6, min_age_val, _, _ = evaluate_single_candidate(
        fact_text="Octopuses have three hearts.",
        cited_ids=["S1"],
        sense=sense,
        llm_verdict={"failed": {}, "min_age": 6, "safety_level": "strict", "fun_score": 5},
        dedupe=DedupeChecker(use_embeddings=False),
    )
    assert checks_age6.all_passed is True and min_age_val == 6

    # 4. Expanded deterministic safe rules
    assert check_safe_rules("Cats drink alcohol from bowls.").passed is False
    assert check_safe_rules("Try jumping off the roof with an umbrella.").passed is False

    # 5. Failed JSON-parse attempts log real tokens and cost in CallCostRecord
    def bad_json_mock(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": "not valid json at all"}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 200, "total_tokens": 600},
            },
        )

    client = LLMClient(
        Settings(groq_api_key="gsk_dummy_offline_key", cache_dir=tmp_path),
        cache=DiskCache(tmp_path, enabled=False),
        max_retries=1,
        http_client=httpx.Client(transport=httpx.MockTransport(bad_json_mock)),
    )
    ledger: list[CallCostRecord] = []
    with pytest.raises(RuntimeError):
        client.complete_json(stage="generate", model="openai/gpt-oss-20b", prompt="test", ledger=ledger, use_cache=False)
    assert len(ledger) == 1
    assert ledger[0].succeeded is False
    assert ledger[0].prompt_tokens == 400 and ledger[0].completion_tokens == 200 and ledger[0].paid_cost_usd > 0.0


def test_judge_saves_each_batch_resumes_after_interruption_and_covers_22_verdicts(tmp_path: Path) -> None:
    from src.judge import JUDGE_MAX_OUTPUT_TOKENS, audit_pool_with_batch_resume
    from src.models import CallCostRecord

    assert JUDGE_MAX_OUTPUT_TOKENS >= 4096

    pool = [_candidate("koala", f"Koalas sleep for {i} hours on eucalyptus branch {i}.") for i in range(1, 26)]
    ckpt = tmp_path / "judge_ckpt.json"

    class InterruptibleFakeJudgeLLM:
        def __init__(self, fail_on_call: int | None = None) -> None:
            self.fail_on_call = fail_on_call
            self.calls = 0
            self.batch_sizes_seen: list[int] = []
            self.max_tokens_seen: list[int] = []

        def complete_json(
            self,
            *,
            stage: str,
            model: str,
            prompt: str,
            ledger: list[CallCostRecord],
            max_output_tokens: int = 1800,
            **_: object,
        ) -> dict:
            assert stage == "eval_judge"
            self.calls += 1
            self.max_tokens_seen.append(max_output_tokens)
            # Count how many numbered items (0..N-1) are in this batch prompt
            n_items = sum(1 for line in prompt.splitlines() if '. subject="' in line)
            self.batch_sizes_seen.append(n_items)
            if self.fail_on_call is not None and self.calls == self.fail_on_call:
                raise RuntimeError("Simulated HTTP 429 daily RPD limit on batch 2")
            ledger.append(
                CallCostRecord(
                    stage="eval_judge",
                    provider="gemini",
                    model=model,
                    prompt_tokens=1500,
                    completion_tokens=600,
                    total_tokens=2100,
                    succeeded=True,
                )
            )
            return {
                "audits": [
                    {"index": i, "failed": {} if i % 5 != 0 else {"fun": "Dry test line"}}
                    for i in range(n_items)
                ]
            }

    # Run 1: Batch 1 (22 items) succeeds and checkpoints; Batch 2 (3 items) throws 429
    llm_run1 = InterruptibleFakeJudgeLLM(fail_on_call=2)
    ledger1: list[CallCostRecord] = []
    with pytest.raises(RuntimeError, match="429"):
        audit_pool_with_batch_resume(
            pool=pool,
            llm=llm_run1,  # type: ignore[arg-type]
            ledger=ledger1,
            checkpoint_path=ckpt,
            batch_size=22,
        )
    assert ckpt.exists()
    assert llm_run1.batch_sizes_seen == [22, 3]
    assert all(mt >= 4096 for mt in llm_run1.max_tokens_seen)

    # Run 2 (Resume): Batch 1's 22 verdicts load from ckpt; ONLY the remaining 3 items call the LLM!
    llm_run2 = InterruptibleFakeJudgeLLM(fail_on_call=None)
    ledger2: list[CallCostRecord] = []
    verdicts = audit_pool_with_batch_resume(
        pool=pool,
        llm=llm_run2,  # type: ignore[arg-type]
        ledger=ledger2,
        checkpoint_path=ckpt,
        batch_size=22,
    )
    assert llm_run2.calls == 1
    assert llm_run2.batch_sizes_seen == [3]
    assert len(verdicts) == 25
    assert verdicts[0] == {"fun": "Dry test line"}
    assert verdicts[1] == {}


def test_best_sentence_hedge_preservation_check_and_verifier_context_rule() -> None:
    from src.checks import check_true_citation_rules
    from src.models import ResolvedTopicSense
    from src.pipeline import build_verifier_prompt

    smap = {
        "S1": EvidenceSnippet(
            snippet_id="S1",
            source_url="https://en.wikipedia.org/wiki/Test",
            source_title="Animal",
            revision_or_qid="enwiki_rev:1",
            quote="[Behavior] Some grazing animals eat mixed plants, but prefer to eat 70% clover and 30% grass.",
        ),
        "S2": EvidenceSnippet(
            snippet_id="S2",
            source_url="https://en.wikipedia.org/wiki/Test",
            source_title="Animal",
            revision_or_qid="enwiki_rev:1",
            quote="[Habitat] Herds graze on open plains. Grazing in this manner uses rocky land that might be unsuitable for crops.",
        ),
        "S3": EvidenceSnippet(
            snippet_id="S3",
            source_url="https://en.wikipedia.org/wiki/Test",
            source_title="Animal",
            revision_or_qid="enwiki_rev:1",
            quote="[Lifespan] Adults have thick fur, and may hibernate during harsh winters. The reserve opened on 15 May 2010.",
        ),
    }

    # 1. Dropping 'prefer' fails true; keeping 'prefer' passes
    v_drop_pref = check_true_citation_rules(
        fact_text="These grazing animals eat 70% clover and 30% grass.",
        cited_ids=["S1"],
        snippet_map=smap,
    )
    assert v_drop_pref.passed is False and "prefer" in (v_drop_pref.reason or "")

    v_keep_pref = check_true_citation_rules(
        fact_text="These grazing animals prefer to eat 70% clover and 30% grass.",
        cited_ids=["S1"],
        snippet_map=smap,
    )
    assert v_keep_pref.passed is True

    # 2. Dropping 'might' on the matching 2nd sentence fails true; keeping 'might'/'can' or stating only 1st sentence passes
    v_drop_might = check_true_citation_rules(
        fact_text="Grazing uses rocky land that is unsuitable for crops.",
        cited_ids=["S2"],
        snippet_map=smap,
    )
    assert v_drop_might.passed is False and "might" in (v_drop_might.reason or "")

    v_keep_might = check_true_citation_rules(
        fact_text="Grazing uses rocky land that might be unsuitable for crops.",
        cited_ids=["S2"],
        snippet_map=smap,
    )
    assert v_keep_might.passed is True

    v_first_sent = check_true_citation_rules(
        fact_text="Herds graze across wide open plains.",
        cited_ids=["S2"],
        snippet_map=smap,
    )
    assert v_first_sent.passed is True

    # 3. Dropping modal 'may' fails true; stating unhedged first clause or calendar 'May' passes
    v_drop_may = check_true_citation_rules(
        fact_text="Adults hibernate during harsh winters.",
        cited_ids=["S3"],
        snippet_map=smap,
    )
    assert v_drop_may.passed is False and "may" in (v_drop_may.reason or "")

    v_calendar_may = check_true_citation_rules(
        fact_text="The animal reserve opened on 15 May 2010.",
        cited_ids=["S3"],
        snippet_map=smap,
    )
    assert v_calendar_may.passed is True

    # 4. Verifier prompt allows adding topic name for standalone context when section heading supports it
    vp = build_verifier_prompt(
        ResolvedTopicSense(raw_query="fireworks", canonical_title="Fireworks", snippets=[smap["S1"]]),
        [{"fact_text": "A crackle firework makes popping sounds.", "citations": ["S1"]}],
    )
    assert "adding the topic name for standalone context" in vp


def test_final_freeze_religious_punctuation_hedges_and_verifier_rules() -> None:
    from src.checks import (
        check_clear_on_its_own_rules,
        check_neutral_rules,
        check_true_citation_rules,
        count_sentences,
    )
    from src.models import ResolvedTopicSense
    from src.pipeline import build_verifier_prompt

    # 1. Religious topics: belief/supernatural claims require attribution; history, art, and culture go to verifier
    assert check_neutral_rules("Ganesha removes obstacles.", "religious_or_belief").passed is False
    assert check_neutral_rules("Ganesha grants wishes and brings prosperity.", "religious_or_belief").passed is False
    assert check_neutral_rules("Many Hindus pray to Ganesha before starting something new.", "religious_or_belief").passed is True
    assert check_neutral_rules(
        "Statues of Ganesha in Indian art often show him holding a bowl of sweet modak dumplings.",
        "religious_or_belief",
    ).passed is True
    assert check_neutral_rules(
        "Public Ganesha festivals in Mumbai grew into major community celebrations in 1893.",
        "religious_or_belief",
    ).passed is True

    # 2. Punctuation check: allow closing quotes or brackets after . ! ? (while still catching missing punctuation & 2 sentences)
    for valid_quoted in (
        'In films, fans call Godzilla "King of the Monsters."',
        "Some octopuses hide inside coconut shells (a clever portable shelter!)",
        "Early texts mention Ganesha [in Sanskrit verse.]",
    ):
        assert count_sentences(valid_quoted) == 1
        assert check_clear_on_its_own_rules(
            fact_text=valid_quoted,
            subject_terms=["godzilla", "octopus", "octopuses", "ganesha"],
        ).passed is True

    assert check_clear_on_its_own_rules(
        fact_text='In films, fans call Godzilla "King of the Monsters"',
        subject_terms=["godzilla"],
    ).passed is False
    assert check_clear_on_its_own_rules(
        fact_text='Fans shouted "Run from Godzilla!" Then everyone fled.',
        subject_terms=["godzilla"],
    ).passed is False

    # 3. Hedge check: also covers "possibly", "suggests", and "unclear"
    smap = {
        "S1": EvidenceSnippet(
            snippet_id="S1",
            source_url="https://en.wikipedia.org/wiki/Test",
            source_title="Octopus",
            revision_or_qid="enwiki_rev:1",
            quote="[History] Bronze Age art shows octopuses, possibly as early as 1650 BCE.",
        ),
        "S2": EvidenceSnippet(
            snippet_id="S2",
            source_url="https://en.wikipedia.org/wiki/Test",
            source_title="Octopus",
            revision_or_qid="enwiki_rev:1",
            quote="[Evolution] Fossil evidence suggests octopuses lived 300 million years ago.",
        ),
        "S3": EvidenceSnippet(
            snippet_id="S3",
            source_url="https://en.wikipedia.org/wiki/Test",
            source_title="Octopus",
            revision_or_qid="enwiki_rev:1",
            quote="[Sleep] Octopuses change skin colour while sleeping, though the exact reason is unclear.",
        ),
    }

    # "possibly" dropped vs kept vs unhedged first clause
    v_drop_poss = check_true_citation_rules(
        fact_text="Bronze Age art shows octopuses as early as 1650 BCE.",
        cited_ids=["S1"],
        snippet_map=smap,
    )
    assert v_drop_poss.passed is False and "possibly" in (v_drop_poss.reason or "")
    assert check_true_citation_rules(
        fact_text="Bronze Age art shows octopuses, possibly as early as 1650 BCE.",
        cited_ids=["S1"],
        snippet_map=smap,
    ).passed is True
    assert check_true_citation_rules(
        fact_text="Bronze Age art shows octopuses on ancient pottery.",
        cited_ids=["S1"],
        snippet_map=smap,
    ).passed is True

    # "suggests" dropped vs kept
    v_drop_sug = check_true_citation_rules(
        fact_text="Octopuses lived 300 million years ago.",
        cited_ids=["S2"],
        snippet_map=smap,
    )
    assert v_drop_sug.passed is False and "suggest" in (v_drop_sug.reason or "")
    assert check_true_citation_rules(
        fact_text="Fossil evidence suggests octopuses lived 300 million years ago.",
        cited_ids=["S2"],
        snippet_map=smap,
    ).passed is True

    # "unclear" dropped on hedged clause vs kept vs unhedged first clause
    v_drop_unc = check_true_citation_rules(
        fact_text="The exact reason octopuses change colour while sleeping is camouflage.",
        cited_ids=["S3"],
        snippet_map=smap,
    )
    assert v_drop_unc.passed is False and "unclear" in (v_drop_unc.reason or "")
    assert check_true_citation_rules(
        fact_text="Octopuses change colour while sleeping, though the exact reason is unclear.",
        cited_ids=["S3"],
        snippet_map=smap,
    ).passed is True
    assert check_true_citation_rules(
        fact_text="Octopuses change skin colour while sleeping.",
        cited_ids=["S3"],
        snippet_map=smap,
    ).passed is True

    # 4. Verifier prompt covers run-on/garbled sentences, single-species overgeneralization, and "about N" == "average of N"
    vp = build_verifier_prompt(
        ResolvedTopicSense(
            raw_query="Ganesha",
            canonical_title="Ganesha",
            entity_kind="religious_or_belief",
            snippets=[smap["S1"]],
        ),
        [{"fact_text": "Statues of Ganesha appear across India.", "citations": ["S1"]}],
    )
    assert "run-on sentences (comma splices" in vp
    assert "garbled" in vp
    assert "one specific species" in vp
    assert "'about N' and 'average of N' mean the same" in vp
    assert "ONLY for religious belief or supernatural claims" in vp


def test_narrow_freeze_bare_subject_plural_verb_same_snippet_number_dedupe_and_religious_title(tmp_path: Path) -> None:
    from src.catalogue import CatalogueService
    from src.checks import DedupeChecker, check_clear_on_its_own_rules, check_neutral_rules
    from src.models import ResolvedTopicSense
    from src.pipeline import build_generator_prompt

    # 1. Generator prompt allows plural/article subjects; code check rejects bare singular + "are"/"have"
    oct_snip = EvidenceSnippet(
        snippet_id="S1",
        source_url="https://en.wikipedia.org/wiki/Octopus",
        source_title="Octopus",
        revision_or_qid="enwiki_rev:1",
        quote="[Lead] An octopus (pl.: octopuses) is a soft-bodied, eight-limbed mollusc.",
    )
    gp = build_generator_prompt(
        ResolvedTopicSense(raw_query="octopus", canonical_title="Octopus", snippets=[oct_snip]),
        max_candidates=6,
    )
    assert "Octopuses" in gp and "An octopus" in gp

    for bad_open in (
        "Octopus are soft-bodied marine animals with eight arms.",
        "Octopus have three hearts that pump blue blood.",
    ):
        v_bad = check_clear_on_its_own_rules(
            fact_text=bad_open,
            subject_terms=["Octopus", "octopus", "octopuses"],
            evidence_texts=[oct_snip.quote],
        )
        assert v_bad.passed is False
        assert "bare singular subject" in (v_bad.reason or "")

    for good_open in (
        "Octopuses have three hearts that pump blue blood.",
        "An octopus has three hearts that pump blue blood.",
    ):
        assert check_clear_on_its_own_rules(
            fact_text=good_open,
            subject_terms=["Octopus", "octopus", "octopuses"],
            evidence_texts=[oct_snip.quote],
        ).passed is True

    # Pluralia tantum ("Cattle are/have...") and regular plurals ("Fireworks are...") still pass even if noun-adjunct appears
    assert check_clear_on_its_own_rules(
        fact_text="Cattle have about 22,000 genes.",
        subject_terms=["Cattle", "cow"],
        evidence_texts=["Farmers ran a cattle ranch where the gestation for a cow is nine months."],
    ).passed is True
    assert check_clear_on_its_own_rules(
        fact_text="Cow have about 22,000 genes.",
        subject_terms=["Cattle", "cow"],
        evidence_texts=["Farmers ran a cattle ranch where the gestation for a cow is nine months."],
    ).passed is False
    assert check_clear_on_its_own_rules(
        fact_text="Fireworks are low explosive pyrotechnic devices.",
        subject_terms=["Fireworks", "firework"],
        evidence_texts=["Crowds watched a fireworks display and lit a firework rocket."],
    ).passed is True

    # 2. Dedupe rejects a second fact citing the same snippet with the same number (while allowing different numbers or different articles)
    dedupe = DedupeChecker(use_embeddings=False)
    assert dedupe.check_and_add_if_new(
        "The Moon reflects only about 12% of the light that hits it.",
        cited_snippets=["Moon:S9"],
    ).passed is True
    dup_s9 = dedupe.check_and_add_if_new(
        "The Moon's surface albedo is about 0.12, meaning it reflects 12% of sunlight.",
        cited_snippets=["Moon:S9"],
    )
    assert dup_s9.passed is False and "S9" in (dup_s9.reason or "") and "12" in (dup_s9.reason or "")

    # Different numbers on the same snippet pass ("six" vs "eight" on S3)
    assert dedupe.check_and_add_if_new(
        "Lionel Messi has won six European Golden Shoes.",
        cited_snippets=["Lionel Messi:S3"],
    ).passed is True
    assert dedupe.check_and_add_if_new(
        "Lionel Messi has won eight Ballons d'Or during his career.",
        cited_snippets=["Lionel Messi:S3"],
    ).passed is True
    dup_s3_8 = dedupe.check_and_add_if_new(
        "Lionel Messi has been named FIFA's best player eight times.",
        cited_snippets=["Lionel Messi:S3"],
    )
    assert dup_s3_8.passed is False and "S3" in (dup_s3_8.reason or "") and "8" in (dup_s3_8.reason or "")

    # Different articles sharing snippet label S1 and number 1 do NOT collide
    assert dedupe.check_and_add_if_new(
        "The planet Mercury is the 1st planet from the Sun.",
        cited_snippets=["Mercury (planet):S1"],
    ).passed is True

    # Catalogue ingest boundary also blocks same-snippet + same-number duplicates
    db = LocalSQLiteBackend(tmp_path / "snip_num_dedupe.db")
    db.init_schema()
    cat = CatalogueService(db, use_embeddings_for_ingest_dedupe=False)
    try:
        c1 = _candidate("Lionel Messi", "Lionel Messi has been a UNICEF Goodwill Ambassador since 2010.")
        c2 = _candidate("Lionel Messi", "Lionel Messi travelled to Haiti in 2010 to help children after the quake.")
        ok1, _, _ = cat.ingest_candidate(c1)
        ok2, reason2, _ = cat.ingest_candidate(c2)
        assert ok1 is True
        assert ok2 is False and "S1" in (reason2 or "") and "2010" in (reason2 or "")
    finally:
        db.close()

    # 3. Religious topics: "removes ... obstacles" with words in between still needs "believed" or "Hindus"; "Lord of" title is not enough
    for unattributed_claim in (
        "Ganesha removes both material and spiritual obstacles.",
        "Ganesha is called Vighneshvara, the Lord of Obstacles, who removes both material and spiritual obstacles.",
        "Ganesha, the Lord of Obstacles, removes obstacles for travelers.",
    ):
        v_rel = check_neutral_rules(unattributed_claim, "religious_or_belief")
        assert v_rel.passed is False, f"Expected failure on: {unattributed_claim}"

    for attributed_claim in (
        "Hindus believe Ganesha, the Lord of Obstacles, removes both material and spiritual obstacles.",
        "Ganesha is believed to remove both material and spiritual obstacles.",
    ):
        assert check_neutral_rules(attributed_claim, "religious_or_belief").passed is True


def test_strict_panel_repro_regressions(tmp_path: Path) -> None:
    """Verify recall holding recalled evidence, fail-closed server ingest verification, scale LRU, matcher, and singleflight."""
    from concurrent.futures import ThreadPoolExecutor
    import time
    from src.catalogue import CatalogueService
    from src.matcher import TopicMatcher
    from src.models import CallCostRecord, ResolvedTopicSense, TopicRunResult
    from src.pipeline import FactPipeline

    # 1. Server-side evidence + LLM verifier test harness for /catalogue/ingest and recall-evidence hold
    server_s1 = EvidenceSnippet(
        snippet_id="S1",
        source_url="https://en.wikipedia.org/wiki/Octopus",
        source_title="Octopus",
        revision_or_qid="enwiki_rev:777",
        quote="[Anatomy] An octopus (pl.: octopuses) has three hearts: two branchial hearts pump blood to the gills.",
    )
    server_s2 = EvidenceSnippet(
        snippet_id="S2",
        source_url="https://en.wikipedia.org/wiki/Octopus",
        source_title="Octopus",
        revision_or_qid="enwiki_rev:777",
        quote="[Camouflage] Octopuses disguise themselves quickly using specialized skin cells.",
    )

    class AuthoritativeServerRetriever:
        def __init__(self) -> None:
            self.fail_fetch = False

        def resolve_topic(self, q: str) -> list[ResolvedTopicSense]:
            if self.fail_fetch:
                raise RuntimeError("Simulated Wikimedia network outage")
            if q.strip().lower() in ("octopus", "octopuses"):
                return [
                    ResolvedTopicSense(
                        raw_query="octopus",
                        canonical_title="Octopus",
                        wikidata_qid="Q40152",
                        aliases=["octopus", "octopuses"],
                        snippets=[server_s1, server_s2],
                    )
                ]
            return []

    class AuthoritativeServerVerifierLLM:
        def __init__(self) -> None:
            self.mode = "normal"  # "normal" | "raise_error" | "empty_verdicts" | "reject_llm"
            self.seen_prompts: list[str] = []

        def complete_json(self, *, stage: str, model: str, prompt: str, ledger: list[CallCostRecord], **_: object) -> dict:
            assert stage == "verify", "Ingest must run only the verifier, never the generator!"
            self.seen_prompts.append(prompt)
            if self.mode == "raise_error":
                raise RuntimeError("Simulated Groq 503 outage")
            if self.mode == "empty_verdicts":
                return {"verdicts": []}
            ledger.append(
                CallCostRecord(
                    stage="verify",
                    provider="groq",
                    model=model,
                    prompt_tokens=220,
                    completion_tokens=70,
                    total_tokens=290,
                    paid_cost_usd=0.00012,
                    succeeded=True,
                )
            )
            if self.mode == "reject_llm" or "purple lemonade" in prompt or "smarter than sharks" in prompt:
                return {
                    "verdicts": [
                        {
                            "index": 0,
                            "failed": {"true": "Unsupported claim rejected by server LLM verifier."},
                            "min_age": 8,
                            "safety_level": "strict",
                            "fun_score": 2,
                        }
                    ]
                }
            return {
                "verdicts": [
                    {"index": 0, "failed": {}, "min_age": 7, "safety_level": "strict", "fun_score": 5}
                ]
            }

    srv_retriever = AuthoritativeServerRetriever()
    srv_llm = AuthoritativeServerVerifierLLM()
    cfg = Settings(admin_api_key="adm", reviewer_api_key="rev", sqlite_db_path=tmp_path / "ingest_sec.db", cache_dir=tmp_path)
    sec_db = LocalSQLiteBackend(tmp_path / "ingest_sec.db")
    sec_db.init_schema()
    sec_pipe = FactPipeline(
        settings=cfg,
        retriever=srv_retriever,  # type: ignore[arg-type]
        llm_client=srv_llm,  # type: ignore[arg-type]
        use_embeddings_for_dedupe=False,
    )
    sec_app = create_app(
        settings=cfg,
        backend=sec_db,
        pipeline=sec_pipe,
        auto_seed=False,
        use_embeddings_for_ingest_dedupe=False,
    )
    adm_h = {"X-Admin-Key": "adm"}
    rev_h = {"X-Reviewer-Key": "rev"}
    try:
        with TestClient(sec_app) as client:
            # A. Ingest ignores caller-supplied quotes, fetches server evidence, and runs server LLM verifier
            tampered_cand = _candidate("octopus", "Octopuses have three hearts.")
            tampered_cand.evidence[0].quote = "CALLER POISONED QUOTE - Bananas are yellow."
            r_ok = client.post("/catalogue/ingest", json=tampered_cand.model_dump(), headers=adm_h)
            assert r_ok.status_code == 200, r_ok.text
            fid_s1 = r_ok.json()["fact_id"]
            # Verifier prompt saw the SERVER quote, NEVER the caller's "Bananas are yellow." quote!
            assert "Bananas are yellow" not in srv_llm.seen_prompts[-1]
            assert "two branchial hearts pump blood" in srv_llm.seen_prompts[-1]
            # Stored audit record carries the authoritative SERVER quote, not the caller quote!
            stored_audit = client.get(f"/facts/{fid_s1}/audit").json()
            assert stored_audit["evidence"][0]["quote"] == server_s1.quote

            # B. Fabricated claim fails closed against server quote + LLM verifier even when caller sends matching fake quote
            fab_cand = _candidate("octopus", "Octopuses have nine hearts that pump purple lemonade.")
            fab_cand.evidence[0].quote = "Octopuses have nine hearts that pump purple lemonade."
            r_fab = client.post("/catalogue/ingest", json=fab_cand.model_dump(), headers=adm_h)
            assert r_fab.status_code == 409

            # C. Claim passing deterministic rules (numbers/subject match S1) is still rejected by server LLM verifier
            llm_rej_cand = _candidate("octopus", "Octopuses have three hearts, proving they are smarter than sharks.")
            r_llm_rej = client.post("/catalogue/ingest", json=llm_rej_cand.model_dump(), headers=adm_h)
            assert r_llm_rej.status_code == 409

            # D. Fail closed when unknown snippet_id, when server retriever fails, or when server LLM verifier fails/truncates
            bad_sid_cand = _candidate("octopus", "Octopuses disguise themselves quickly.")
            bad_sid_cand.evidence[0].snippet_id = "S99"
            assert client.post("/catalogue/ingest", json=bad_sid_cand.model_dump(), headers=adm_h).status_code == 409

            s2_cand = _candidate("octopus", "Octopuses disguise themselves quickly using specialized skin cells.")
            s2_cand.evidence[0].snippet_id = "S2"

            srv_retriever.fail_fetch = True
            assert client.post("/catalogue/ingest", json=s2_cand.model_dump(), headers=adm_h).status_code == 409
            srv_retriever.fail_fetch = False

            srv_llm.mode = "raise_error"
            assert client.post("/catalogue/ingest", json=s2_cand.model_dump(), headers=adm_h).status_code == 409
            srv_llm.mode = "empty_verdicts"
            assert client.post("/catalogue/ingest", json=s2_cand.model_dump(), headers=adm_h).status_code == 409
            srv_llm.mode = "normal"

            # E. Recall: recalling fid_s1 (which cited S1) HOLDS any new fact citing S1 (even completely different wording!)
            assert client.post(f"/facts/{fid_s1}/recall", json={"reason": "Source snippet under review"}, headers=adm_h).status_code == 200
            new_on_recalled_s1 = _candidate(
                "octopus",
                "Two branchial hearts in octopuses pump blood straight to the gills.",
            )
            new_on_recalled_s1.evidence[0].snippet_id = "S1"
            r_held = client.post("/catalogue/ingest", json=new_on_recalled_s1.model_dump(), headers=adm_h)
            assert r_held.status_code == 409
            assert "Held:" in r_held.json()["detail"]

            # Even if caller omits snippet_id match trick or cites another ID whose server quote matches recalled quote -> held!
            held_audits = client.get("/audit/candidates", params={"decision": "held_recalled_evidence"}, headers=rev_h).json()
            assert held_audits["count"] == 1
            # Fetch returns 0 active facts while S1 is recalled and the new S1 candidate is held!
            assert client.get("/fetch", params={"topic": "octopus", "reader_id": "r_check"}).json()["hit"] is False

            # Meanwhile, a valid fact citing non-recalled evidence S2 succeeds and IS served!
            r_s2_ok = client.post("/catalogue/ingest", json=s2_cand.model_dump(), headers=adm_h)
            assert r_s2_ok.status_code == 200
            fetched_s2 = client.get("/fetch", params={"topic": "octopus", "reader_id": "r_check"}).json()
            assert fetched_s2["hit"] is True and len(fetched_s2["facts"]) == 1
            assert "disguise themselves" in fetched_s2["facts"][0]["fact_text"]
    finally:
        sec_db.close()

    # 2. Conversational match, "moo" miss queue, bare-Stub fail-closed ingest, and singleflight /generate
    class SlowEmptyStubPipeline:
        def __init__(self) -> None:
            self.runs = 0

        def run_topic(self, t: str, **_: object) -> TopicRunResult:
            self.runs += 1
            time.sleep(0.25)
            return TopicRunResult(run_id="r", topic_query=t, is_ambiguous=False, resolved_senses=[])

    db = LocalSQLiteBackend(tmp_path / "repro_api.db")
    db.init_schema()
    stub_pipe = SlowEmptyStubPipeline()
    app = create_app(
        settings=Settings(
            admin_api_key="adm",
            reviewer_api_key="rev",
            reviewer_max_generates_per_hour=3,
            sqlite_db_path=tmp_path / "repro_api.db",
        ),
        backend=db,
        pipeline=stub_pipe,  # type: ignore[arg-type]
        auto_seed=True,
        use_embeddings_for_ingest_dedupe=False,
    )
    try:
        with TestClient(app) as client:
            r_moo = client.get("/fetch", params={"topic": "moo", "reader_id": "m0"}).json()
            assert r_moo["hit"] is False and r_moo["queued_for_generation"] is True
            assert client.get("/healthz").json()["queued_misses"] >= 1

            r_messi_q = client.get("/fetch", params={"topic": "Messi facts", "reader_id": "m1"}).json()
            assert r_messi_q["hit"] is True and r_messi_q["facts"][0]["topic_title"] == "Lionel Messi"

            r_oct_q = client.get("/fetch", params={"topic": "facts about octopus", "reader_id": "m2"}).json()
            assert r_oct_q["hit"] is True and r_oct_q["facts"][0]["topic_title"] == "Octopus"

            assert client.get("/audit/candidates").status_code == 401
            assert client.get("/audit/candidates", headers=rev_h).status_code == 200

            # With bare Stub() (no server verifier), /catalogue/ingest fails closed (409)!
            assert client.post("/catalogue/ingest", json=_candidate("octopus", "Octopuses have nine hearts.").model_dump(), headers=adm_h).status_code == 409

            def _gen(t: str) -> int:
                return client.post("/generate", json={"topic": t}, headers=rev_h).status_code

            with ThreadPoolExecutor(max_workers=3) as ex:
                codes = list(ex.map(_gen, ["dolphin"] * 3))
            assert codes == [200, 200, 200]
            assert stub_pipe.runs == 1
            assert _gen("shark") == 200
            assert stub_pipe.runs == 2
    finally:
        db.close()

    # 3. Per-topic LRU scale check + compact TopicMatcher memory check
    scale_db = LocalSQLiteBackend(tmp_path / "scale_check.db")
    scale_db.init_schema()
    nt, nf = 500, 25000
    scale_db.execute_batch(
        [("INSERT INTO topics VALUES(?,?,NULL,'general',NULL,'x')", [f"t{i}", f"T{i}"]) for i in range(nt)]
    )
    scale_db.execute_batch(
        [("INSERT INTO topic_aliases VALUES(?,?,'x')", [f"animal{i:06d}", f"t{i}"]) for i in range(nt)]
    )
    scale_db.execute_batch(
        [
            ("INSERT INTO facts VALUES(?,?,?,?,6,'strict',4,'active','[]','{}',0,0,'g','v','r','x')", [f"f{i}", f"t{i % nt}", f"Fact {i}", f"h{i}"])
            for i in range(nf)
        ]
    )
    cat_scale = CatalogueService(scale_db, use_embeddings_for_ingest_dedupe=False)
    try:
        t0 = time.perf_counter()
        res_cold = cat_scale.fetch_facts(topic="animal000001", reader_id="r_scale")
        cold_ms = (time.perf_counter() - t0) * 1000.0
        assert res_cold.hit is True
        assert cold_ms < 150.0
        assert len(cat_scale._topic_facts_lru) == 1
    finally:
        scale_db.close()

    # Compact matcher on 5,000 12-char aliases creates <= 15 delete keys/alias (never 79x 2-delete explosion)
    big_aliases = {f"aliasword{i:04d}": [f"t{i}"] for i in range(5000)}
    m_compact = TopicMatcher(big_aliases, {f"t{i}": None for i in range(5000)})
    total_postings = sum(len(v) for v in m_compact.delete_index.values())
    assert total_postings <= 5000 * 15


def test_passing_facts_beyond_ten_are_recorded_as_rejected_over_topic_cap(tmp_path: Path) -> None:
    from src.models import CallCostRecord, ResolvedTopicSense
    from src.pipeline import FactPipeline

    clauses = [
        "apple orchards", "river valleys", "cloud forests", "stone bridges",
        "tiger reserves", "piano halls", "rocket pads", "candle shops",
        "garden paths", "pencil factories", "island harbours", "violin studios",
    ]
    sn = EvidenceSnippet(
        snippet_id="S1",
        quote="[Lead] Widgets operate across " + ", ".join(clauses) + ".",
        source_url="https://en.wikipedia.org/wiki/Widget",
        source_title="Widget",
        revision_or_qid="1",
    )
    sense = ResolvedTopicSense(
        raw_query="widget",
        canonical_title="Widget",
        entity_kind="general",
        snippets=[sn] + [sn.model_copy(update={"snippet_id": f"S{i}"}) for i in range(2, 7)],
    )

    class _TwoSenseRetriever:
        def resolve_topic(self, _: str) -> list[ResolvedTopicSense]:
            return [sense, sense]

    class _TwelvePassingLLM:
        def __init__(self) -> None:
            self.gen_calls = 0

        def complete_json(self, *, stage: str, model: str, ledger: list[CallCostRecord], **_: object) -> dict:
            ledger.append(CallCostRecord(stage=stage, provider="groq", model=model, total_tokens=100, succeeded=True))  # type: ignore[arg-type]
            if stage == "generate":
                self.gen_calls += 1
                batch = clauses[:6] if self.gen_calls == 1 else clauses[6:]
                return {"candidates": [{"fact_text": f"Widgets operate across {item}.", "citations": ["S1"]} for item in batch]}
            return {
                "verdicts": [
                    {"index": i, "failed": {}, "min_age": 7, "safety_level": "strict", "fun_score": 4}
                    for i in range(7)
                ]
            }

    pipe = FactPipeline(
        settings=Settings(cache_dir=tmp_path),
        llm_client=_TwelvePassingLLM(),  # type: ignore[arg-type]
        retriever=_TwoSenseRetriever(),  # type: ignore[arg-type]
        use_embeddings_for_dedupe=False,
    )
    res = pipe.run_topic("widget")
    assert len(res.kept_facts) == 10
    assert len(res.rejected_candidates) == 2
    assert all(r.decision == "rejected" and r.rank is None for r in res.rejected_candidates)
    assert all(r.rejection_reasons and r.rejection_reasons[0].startswith("over_topic_cap:") for r in res.rejected_candidates)
