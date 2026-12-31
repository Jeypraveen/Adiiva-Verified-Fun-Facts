"""Comprehensive offline tests for Part 2: Store & Fetch, Matcher, Dedupe, Recall, Audit & Restart Survival."""

from __future__ import annotations

import json
from pathlib import Path
from fastapi.testclient import TestClient

from src.api import create_app
from src.config import PROJECT_ROOT, Settings
from src.db import LocalSQLiteBackend
from src.models import (
    CallCostRecord,
    CheckVerdict,
    EvidenceSnippet,
    FactCandidateRecord,
    ResolvedTopicSense,
    SevenChecks,
)
from src.pipeline import FactPipeline


def _all_pass_checks() -> SevenChecks:
    ok = CheckVerdict(passed=True)
    return SevenChecks(
        true=ok,
        safe=ok,
        fun=ok,
        fits_the_age=ok,
        clear_on_its_own=ok,
        neutral=ok,
        new=ok,
    )


def _make_candidate(
    *,
    topic_query: str,
    resolved_topic: str,
    fact_text: str,
    min_age: int = 7,
    safety_level: str = "strict",
    fun_score: int = 4,
    sense_label: str | None = None,
    qid: str = "Q1",
    snippet_id: str = "S1",
) -> FactCandidateRecord:
    return FactCandidateRecord(
        run_id="run_test01",
        topic_query=topic_query,
        resolved_topic=resolved_topic,
        sense_label=sense_label,
        entity_kind="ambiguous_sense" if sense_label else "general",
        wikidata_qid=qid,
        fact_text=fact_text,
        decision="kept",
        rank=1,
        checks=_all_pass_checks(),
        rejection_reasons=[],
        min_age=min_age,
        safety_level=safety_level,  # type: ignore[arg-type]
        fun_score=fun_score,
        evidence=[
            EvidenceSnippet(
                snippet_id=snippet_id,
                source_url="https://en.wikipedia.org/wiki/Test",
                source_title=resolved_topic,
                revision_or_qid="enwiki_rev:1",
                quote=fact_text,
            )
        ],
        direct_cost_usd=0.00012,
        allocated_cost_per_kept_usd=0.00016,
        generator_model="openai/gpt-oss-20b",
        verifier_model="openai/gpt-oss-120b",
    )


class _OfflineServerRetriever:
    def __init__(self, senses: dict[str, list[ResolvedTopicSense]]) -> None:
        self.senses = {k.lower(): v for k, v in senses.items()}

    def resolve_topic(self, raw_query: str) -> list[ResolvedTopicSense]:
        return self.senses.get(raw_query.strip().lower(), [])


class _OfflineServerVerifierLLM:
    def __init__(self, verdicts_by_text: dict[str, dict]) -> None:
        self.verdicts_by_text = verdicts_by_text

    def complete_json(self, *, stage: str, model: str, prompt: str, ledger: list[CallCostRecord], **_: object) -> dict:
        assert stage == "verify"
        ledger.append(
            CallCostRecord(
                stage="verify",
                provider="groq",
                model=model,
                prompt_tokens=150,
                completion_tokens=60,
                total_tokens=210,
                paid_cost_usd=0.00009,
                succeeded=True,
            )
        )
        for txt, v in self.verdicts_by_text.items():
            if f'text="{txt}"' in prompt:
                return {"verdicts": [{"index": 0, **v}]}
        return {"verdicts": [{"index": 0, "failed": {}, "min_age": 7, "safety_level": "strict", "fun_score": 4}]}


class ExplodingPipeline:
    """Guarantees GET /fetch never touches run_topic, while supporting offline server ingest verification."""

    def __init__(self, delegate: FactPipeline | None = None) -> None:
        self._delegate = delegate

    def run_topic(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("GET /fetch MUST NEVER invoke the LLM pipeline!")

    def verify_ingest_candidate(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        if self._delegate is None:
            raise RuntimeError("No server verification delegate configured.")
        return self._delegate.verify_ingest_candidate(*args, **kwargs)


def _build_seeded_test_client(db_path: Path) -> tuple[TestClient, LocalSQLiteBackend]:
    backend = LocalSQLiteBackend(db_path)
    backend.init_schema()
    settings = Settings(admin_api_key="secret_admin_key", sqlite_db_path=db_path)
    app = create_app(
        settings=settings,
        backend=backend,
        pipeline=ExplodingPipeline(),  # type: ignore[arg-type]
        auto_seed=True,
        use_embeddings_for_ingest_dedupe=False,
    )
    return TestClient(app), backend


def test_fetch_plurals_synonyms_short_word_typos_and_valid_word_miss_guard(tmp_path: Path) -> None:
    db_file = tmp_path / "cat.db"
    client_ctx, backend = _build_seeded_test_client(db_file)
    try:
        with client_ctx as client:
            # 1. Synonyms from Wikidata aliases ("cow", "cows", "bovine" -> Cattle; "quicksilver" -> Mercury; "gojira" -> Godzilla)
            for syn in ("cow", "cows", "bovine", "domestic cow", "Cattle"):
                r = client.get("/fetch", params={"topic": syn, "reader_id": f"r_{syn}", "limit": 2})
                assert r.status_code == 200
                body = r.json()
                assert body["hit"] is True, f"Failed synonym match for {syn}"
                assert body["facts"][0]["topic_title"] == "Cattle"

            r_qs = client.get("/fetch", params={"topic": "quicksilver", "reader_id": "r_qs", "limit": 1}).json()
            assert r_qs["hit"] is True and r_qs["facts"][0]["topic_title"] == "Mercury (element)"

            r_goj = client.get("/fetch", params={"topic": "gojira", "reader_id": "r_goj", "limit": 1}).json()
            assert r_goj["hit"] is True and r_goj["facts"][0]["topic_title"] == "Godzilla"

            # 2. Plurals & articles ("volcanoes" -> Volcano, "the moon" -> Moon, "octopuses" -> Octopus)
            for q, expected in (("volcanoes", "Volcano"), ("the moon", "Moon"), ("octopuses", "Octopus")):
                r = client.get("/fetch", params={"topic": q, "reader_id": f"r_{q}", "limit": 2})
                assert r.status_code == 200
                assert r.json()["hit"] is True
                assert r.json()["facts"][0]["topic_title"] == expected

            # 3. Short-word 1-letter typos ("cwo" -> cow/Cattle, "mon" -> Moon) & longer typos ("octupus", "volcaneos")
            typo_cases = [
                ("cwo", "Cattle"),
                ("mon", "Moon"),
                ("octupus", "Octopus"),
                ("volcaneos", "Volcano"),
                ("godzila", "Godzilla"),
            ]
            for typo, expected in typo_cases:
                r = client.get("/fetch", params={"topic": typo, "reader_id": f"r_{typo}", "limit": 1})
                assert r.status_code == 200
                data = r.json()
                assert data["hit"] is True, f"Typo '{typo}' did not resolve to '{expected}'"
                assert data["match_strategy"] == "fuzzy_symspell"
                assert data["facts"][0]["topic_title"] == expected

            # 4. Valid-word guard + fast non-blocking miss path ("dog", "sun", "unknown_xyz" must NOT match "cow"/"moon")
            for uncatalogued in ("dog", "sun", "bat", "quantum hoverboard"):
                r = client.get("/fetch", params={"topic": uncatalogued, "reader_id": "r_miss"})
                assert r.status_code == 200
                data = r.json()
                assert data["hit"] is False
                assert data["miss_reason"] == "unknown_topic"
                assert data["facts"] == []
                assert data["server_latency_ms"] < 50.0
    finally:
        backend.close()


def test_ambiguous_topic_mercury_senses_and_sense_filtering(tmp_path: Path) -> None:
    db_file = tmp_path / "ambig.db"
    client_ctx, backend = _build_seeded_test_client(db_file)
    try:
        with client_ctx as client:
            # Unqualified "Mercury" reports ambiguity + all 3 senses
            r_all = client.get("/fetch", params={"topic": "Mercury", "reader_id": "r1", "limit": 10})
            assert r_all.status_code == 200
            d_all = r_all.json()
            assert d_all["hit"] is True
            assert d_all["ambiguous"] is True
            assert set(d_all["available_senses"]) == {"element", "mythology", "planet"}
            served_senses = {f["sense_label"] for f in d_all["facts"]}
            assert len(served_senses) >= 2

            # Filtered by ?sense=planet returns strictly planet facts
            r_planet = client.get(
                "/fetch",
                params={"topic": "Mercury", "sense": "planet", "reader_id": "r2", "limit": 5},
            )
            d_planet = r_planet.json()
            assert d_planet["hit"] is True
            assert all(f["sense_label"] == "planet" for f in d_planet["facts"])

            # Non-existent sense returns fast sense_not_found miss
            r_bad_sense = client.get(
                "/fetch",
                params={"topic": "Mercury", "sense": "automobile", "reader_id": "r2"},
            )
            assert r_bad_sense.json()["hit"] is False
            assert r_bad_sense.json()["miss_reason"] == "sense_not_found"
    finally:
        backend.close()


def test_best_first_per_reader_no_repeats_age_and_strictness_filters(tmp_path: Path) -> None:
    db_file = tmp_path / "filters.db"
    backend = LocalSQLiteBackend(db_file)
    backend.init_schema()
    settings = Settings(admin_api_key="secret_admin_key", sqlite_db_path=db_file, cache_dir=tmp_path)
    c1 = _make_candidate(
        topic_query="wombat",
        resolved_topic="Wombat",
        fact_text="Wombats make cube-shaped poo that does not roll off rocks.",
        min_age=6,
        safety_level="standard",
        fun_score=5,
        snippet_id="S1",
    )
    c2 = _make_candidate(
        topic_query="wombat",
        resolved_topic="Wombat",
        fact_text="Baby wombats stay inside a backward-facing pouch so dirt stays out.",
        min_age=7,
        safety_level="strict",
        fun_score=4,
        snippet_id="S2",
    )
    c3 = _make_candidate(
        topic_query="wombat",
        resolved_topic="Wombat",
        fact_text="Wombat teeth grow continuously throughout life to handle tough grasses.",
        min_age=10,
        safety_level="strict",
        fun_score=3,
        snippet_id="S3",
    )
    wombat_sense = ResolvedTopicSense(
        raw_query="wombat",
        canonical_title="Wombat",
        wikidata_qid="Q1",
        aliases=["wombat", "wombats"],
        snippets=[c1.evidence[0], c2.evidence[0], c3.evidence[0]],
    )
    delegate_pipe = FactPipeline(
        settings=settings,
        retriever=_OfflineServerRetriever({"wombat": [wombat_sense]}),  # type: ignore[arg-type]
        llm_client=_OfflineServerVerifierLLM(
            {
                c1.fact_text: {"failed": {}, "min_age": 6, "safety_level": "standard", "fun_score": 5},
                c2.fact_text: {"failed": {}, "min_age": 7, "safety_level": "strict", "fun_score": 4},
                c3.fact_text: {"failed": {}, "min_age": 10, "safety_level": "strict", "fun_score": 3},
            }
        ),  # type: ignore[arg-type]
        use_embeddings_for_dedupe=False,
    )
    app = create_app(
        settings=settings,
        backend=backend,
        pipeline=ExplodingPipeline(delegate_pipe),  # type: ignore[arg-type]
        auto_seed=False,
        use_embeddings_for_ingest_dedupe=False,
    )
    headers = {"X-Admin-Key": "secret_admin_key"}
    try:
        with TestClient(app) as client:
            for c in (c3, c1, c2):
                resp = client.post("/catalogue/ingest", json=c.model_dump(), headers=headers)
                assert resp.status_code == 200

            # 1. strictness="strict" + age_band="6-8" must filter out c1 (standard) and c3 (min_age=10)
            r_strict_young = client.get(
                "/fetch",
                params={"topic": "wombats", "reader_id": "kid_7yo", "age_band": "6-8", "strictness": "strict"},
            ).json()
            assert r_strict_young["hit"] is True
            assert [f["fact_text"] for f in r_strict_young["facts"]] == [c2.fact_text]

            # Calling again for the same kid_7yo returns all_seen (never repeats!)
            r_repeat = client.get(
                "/fetch",
                params={"topic": "wombats", "reader_id": "kid_7yo", "age_band": "6-8", "strictness": "strict"},
            ).json()
            assert r_repeat["hit"] is False
            assert r_repeat["miss_reason"] == "all_seen"

            # 2. New reader with strictness="standard", age_band="9-12" gets all 3 ordered best-first (5 -> 4 -> 3)
            r_batch1 = client.get(
                "/fetch",
                params={"topic": "wombat", "reader_id": "kid_11yo", "age_band": "9-12", "strictness": "standard", "limit": 2},
            ).json()
            assert [f["fun_score"] for f in r_batch1["facts"]] == [5, 4]

            r_batch2 = client.get(
                "/fetch",
                params={"topic": "wombat", "reader_id": "kid_11yo", "age_band": "9-12", "strictness": "standard", "limit": 2},
            ).json()
            assert [f["fun_score"] for f in r_batch2["facts"]] == [3]
    finally:
        backend.close()


def test_near_duplicate_refusal_recall_tombstone_audit_and_restart_survival(tmp_path: Path) -> None:
    db_file = tmp_path / "durable.db"
    headers = {"X-Admin-Key": "secret_admin_key"}

    # --- INSTANCE 1 (Before Restart) ---
    b1 = LocalSQLiteBackend(db_file)
    b1.init_schema()
    f_orig = _make_candidate(
        topic_query="octopus",
        resolved_topic="Octopus",
        fact_text="Octopuses have three hearts.",
        fun_score=5,
        snippet_id="S1",
    )
    f_second = _make_candidate(
        topic_query="octopus",
        resolved_topic="Octopus",
        fact_text="Octopuses have eight arms lined with suction cups.",
        fun_score=4,
        snippet_id="S2",
    )
    f_near_dup = _make_candidate(
        topic_query="octopus",
        resolved_topic="Octopus",
        fact_text="Octopus hearts: three of them.",
        fun_score=4,
        snippet_id="S1",
    )
    oct_sense = ResolvedTopicSense(
        raw_query="octopus",
        canonical_title="Octopus",
        wikidata_qid="Q1",
        aliases=["octopus", "octopuses"],
        snippets=[f_orig.evidence[0], f_second.evidence[0]],
    )
    oct_delegate = FactPipeline(
        settings=Settings(admin_api_key="secret_admin_key", sqlite_db_path=db_file, cache_dir=tmp_path),
        retriever=_OfflineServerRetriever({"octopus": [oct_sense]}),  # type: ignore[arg-type]
        llm_client=_OfflineServerVerifierLLM(
            {
                f_orig.fact_text: {"failed": {}, "min_age": 7, "safety_level": "strict", "fun_score": 5},
                f_second.fact_text: {"failed": {}, "min_age": 7, "safety_level": "strict", "fun_score": 4},
                f_near_dup.fact_text: {"failed": {}, "min_age": 7, "safety_level": "strict", "fun_score": 4},
            }
        ),  # type: ignore[arg-type]
        use_embeddings_for_dedupe=False,
    )
    app1 = create_app(
        settings=Settings(admin_api_key="secret_admin_key", sqlite_db_path=db_file, cache_dir=tmp_path),
        backend=b1,
        pipeline=ExplodingPipeline(oct_delegate),  # type: ignore[arg-type]
        auto_seed=False,
        use_embeddings_for_ingest_dedupe=False,
    )
    with TestClient(app1) as c_app1:

        # Auth check: ingest without X-Admin-Key is blocked
        assert c_app1.post("/catalogue/ingest", json=f_orig.model_dump()).status_code == 401

        res1 = c_app1.post("/catalogue/ingest", json=f_orig.model_dump(), headers=headers)
        assert res1.status_code == 200
        fid_1 = res1.json()["fact_id"]

        res2 = c_app1.post("/catalogue/ingest", json=f_second.model_dump(), headers=headers)
        assert res2.status_code == 200
        fid_2 = res2.json()["fact_id"]

        # Near-duplicate MUST be refused with 409 and audited as refused_duplicate
        res_dup = c_app1.post("/catalogue/ingest", json=f_near_dup.model_dump(), headers=headers)
        assert res_dup.status_code == 409
        assert c_app1.get("/audit/candidates", params={"decision": "refused_duplicate"}).status_code == 401
        audits = c_app1.get("/audit/candidates", params={"decision": "refused_duplicate"}, headers=headers).json()
        assert audits["count"] == 1
        assert audits["records"][0]["fact_text"] == "Octopus hearts: three of them."

        # Reader 'alice' fetches limit=1 -> sees fid_1 ("Octopuses have three hearts.")
        fetch_a1 = c_app1.get("/fetch", params={"topic": "octopus", "reader_id": "alice", "limit": 1}).json()
        assert [f["fact_id"] for f in fetch_a1["facts"]] == [fid_1]

        # Recall fid_2 with an explicit recorded reason
        rec_resp = c_app1.post(
            f"/facts/{fid_2}/recall",
            json={"reason": "Pulled during verification drill: phrasing under review."},
            headers=headers,
        )
        assert rec_resp.status_code == 200

    b1.close()

    # --- INSTANCE 2 (Fresh Process / Simulated Restart Against Same DB) ---
    b2 = LocalSQLiteBackend(db_file)
    b2.init_schema()
    app2 = create_app(
        settings=Settings(admin_api_key="secret_admin_key", sqlite_db_path=db_file),
        backend=b2,
        pipeline=ExplodingPipeline(),  # type: ignore[arg-type]
        auto_seed=False,
        use_embeddings_for_ingest_dedupe=False,
    )
    try:
        with TestClient(app2) as c_app2:
            # 1. Recall survived restart: new reader 'bob' must NOT receive recalled fid_2
            fetch_bob = c_app2.get("/fetch", params={"topic": "octopus", "reader_id": "bob", "limit": 5}).json()
            assert [f["fact_id"] for f in fetch_bob["facts"]] == [fid_1]

            # 2. Reader history survived restart: 'alice' already saw fid_1 before restart and fid_2 is recalled -> no active unseen facts left!
            fetch_alice_after = c_app2.get("/fetch", params={"topic": "octopus", "reader_id": "alice", "limit": 5}).json()
            assert fetch_alice_after["hit"] is False
            assert fetch_alice_after["miss_reason"] == "all_seen"

            # 3. Audit trail survived restart with evidence, checks, cost, and recall reason intact
            audit_doc = c_app2.get(f"/facts/{fid_2}/audit").json()
            assert audit_doc["status"] == "recalled"
            assert len(audit_doc["evidence"]) == 1
            assert audit_doc["checks"]["true"]["passed"] is True
            assert audit_doc["recalls"][0]["reason"] == "Pulled during verification drill: phrasing under review."
    finally:
        b2.close()


def test_reviewer_key_permissions_cached_generate_rate_limits_and_llm_free_fetch(tmp_path: Path) -> None:
    from src.models import TopicRunResult

    class SpyPipeline:
        def __init__(self, ingest_delegate: FactPipeline) -> None:
            self.called_topics: list[str] = []
            self._ingest_delegate = ingest_delegate

        def verify_ingest_candidate(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            return self._ingest_delegate.verify_ingest_candidate(*args, **kwargs)

        def run_topic(self, topic_query: str, **_: object) -> TopicRunResult:
            self.called_topics.append(topic_query)
            cand = _make_candidate(
                topic_query=topic_query,
                resolved_topic=topic_query.title(),
                fact_text=f"{topic_query.title()} facts are verified offline in this spy test.",
                fun_score=4,
            )
            return TopicRunResult(
                run_id=f"run_{len(self.called_topics)}",
                topic_query=topic_query,
                is_ambiguous=False,
                resolved_senses=[topic_query.title()],
                kept_facts=[cand],
                rejected_candidates=[],
                call_ledger=[],
                total_cost_usd=0.00015,
                cost_per_1000_kept_usd=0.15,
            )

    db_file = tmp_path / "reviewer_guard.db"
    backend = LocalSQLiteBackend(db_file)
    backend.init_schema()
    settings = Settings(
        admin_api_key="strong_admin_secret",
        reviewer_api_key="separate_reviewer_secret",
        reviewer_max_generates_per_hour=2,
        reviewer_max_generates_per_day=5,
        sqlite_db_path=db_file,
        cache_dir=tmp_path,
    )
    koala_sense = ResolvedTopicSense(
        raw_query="koala",
        canonical_title="Koala",
        wikidata_qid="Q1",
        aliases=["koala", "koalas"],
        snippets=[
            EvidenceSnippet(
                snippet_id="S1",
                source_url="https://en.wikipedia.org/wiki/Koala",
                source_title="Koala",
                revision_or_qid="enwiki_rev:1",
                quote="Koalas sleep up to twenty hours a day in eucalyptus trees.",
            )
        ],
    )
    koala_delegate = FactPipeline(
        settings=settings,
        retriever=_OfflineServerRetriever({"koala": [koala_sense]}),  # type: ignore[arg-type]
        llm_client=_OfflineServerVerifierLLM({}),  # type: ignore[arg-type]
        use_embeddings_for_dedupe=False,
    )
    spy = SpyPipeline(koala_delegate)
    app = create_app(
        settings=settings,
        backend=backend,
        pipeline=spy,  # type: ignore[arg-type]
        auto_seed=True,
        use_embeddings_for_ingest_dedupe=False,
    )
    rev_headers = {"X-Reviewer-Key": "separate_reviewer_secret"}
    admin_headers = {"X-Admin-Key": "strong_admin_secret"}

    try:
        with TestClient(app) as client:
            # 1. GET /fetch and GET /healthz stay completely unauthenticated, tiny, and NEVER call the pipeline or load fastembed
            from src.checks import LazyEmbedder

            prev_embed_model = LazyEmbedder._model
            LazyEmbedder._model = None
            try:
                r_hz = client.get("/healthz")
                assert r_hz.status_code == 200 and r_hz.json()["status"] == "ok"
                assert len(r_hz.content) < 250

                r_fetch = client.get("/fetch", params={"topic": "octopus", "reader_id": "pub_reader", "limit": 2})
                assert r_fetch.status_code == 200 and r_fetch.json()["hit"] is True
                assert spy.called_topics == []
                assert LazyEmbedder._model is None, "fastembed must NEVER load on /healthz or /fetch!"
            finally:
                LazyEmbedder._model = prev_embed_model

            sample_fact_id = r_fetch.json()["facts"][0]["fact_id"]

            # 2. Missing or wrong key on POST /generate returns 401
            assert client.post("/generate", json={"topic": "honeybee"}).status_code == 401
            assert (
                client.post(
                    "/generate",
                    json={"topic": "honeybee"},
                    headers={"X-Reviewer-Key": "wrong_key"},
                ).status_code
                == 401
            )

            # 3. Reviewer key is strictly FORBIDDEN on recall and ingest (admin-only -> 401)
            assert (
                client.post(
                    f"/facts/{sample_fact_id}/recall",
                    json={"reason": "Reviewer attempting recall"},
                    headers=rev_headers,
                ).status_code
                == 401
            )
            assert (
                client.post(
                    f"/facts/{sample_fact_id}/recall",
                    json={"reason": "Reviewer passing reviewer key inside X-Admin-Key"},
                    headers={"X-Admin-Key": "separate_reviewer_secret"},
                ).status_code
                == 401
            )
            dummy_cand = _make_candidate(
                topic_query="koala",
                resolved_topic="Koala",
                fact_text="Koalas sleep up to twenty hours a day in eucalyptus trees.",
            )
            assert (
                client.post("/catalogue/ingest", json=dummy_cand.model_dump(), headers=rev_headers).status_code
                == 401
            )
            # Admin key still works on ingest
            assert (
                client.post("/catalogue/ingest", json=dummy_cand.model_dump(), headers=admin_headers).status_code
                == 200
            )

            # 4. Topic length cap rejects overly long topic strings (>80 chars) with 422
            too_long = "x" * 85
            assert client.post("/generate", json={"topic": too_long}, headers=rev_headers).status_code == 422

            # 5. Cached / already-catalogued topic ("octopus", "cow") returns immediately WITHOUT calling the LLM
            r_cached = client.post("/generate", json={"topic": "cow"}, headers=rev_headers)
            assert r_cached.status_code == 200
            d_cached = r_cached.json()
            assert d_cached["cached_result"] is True
            assert len(d_cached["kept_facts"]) > 0
            assert spy.called_topics == []  # 0 pipeline calls!

            # 6. Reviewer generates 2 new uncached topics -> succeeds, and re-asking either hits cache with 0 extra calls
            r_g1 = client.post("/generate", json={"topic": "honeybee"}, headers=rev_headers)
            assert r_g1.status_code == 200 and r_g1.json()["cached_result"] is False
            assert spy.called_topics == ["honeybee"]

            r_g1_again = client.post("/generate", json={"topic": "honeybee"}, headers=rev_headers)
            assert r_g1_again.status_code == 200 and r_g1_again.json()["cached_result"] is True
            assert spy.called_topics == ["honeybee"]  # Still 1 call!

            r_g2 = client.post("/generate", json={"topic": "narwhal"}, headers=rev_headers)
            assert r_g2.status_code == 200
            assert spy.called_topics == ["honeybee", "narwhal"]

            # 7. 3rd uncached topic within the hour triggers 429 with explicit reset timestamp & Retry-After header
            r_g3 = client.post("/generate", json={"topic": "axolotl"}, headers=rev_headers)
            assert r_g3.status_code == 429
            assert "Retry-After" in r_g3.headers
            detail = r_g3.json()["detail"]
            assert "Resets in" in detail and "2/hour" in detail
            assert spy.called_topics == ["honeybee", "narwhal"]
    finally:
        backend.close()


def test_reader_seen_lookup_is_scoped_to_candidate_facts_not_whole_history(tmp_path: Path) -> None:
    """The per-fetch reader_seen read must cost O(candidates), not O(reader lifetime history).

    An unscoped `SELECT fact_id FROM reader_seen WHERE reader_id = ?` loads every fact a reader has
    ever seen on every fetch. At the Constraints scale (5M readers, 50M facts) a heavy reader would
    pay a multi-thousand-row read to be served 5 facts, which is the single largest obstacle to the
    2,000 RPS / sub-50ms p99 target. This test pins the scoped form and the no-repeat behaviour it
    must preserve.
    """
    db_file = tmp_path / "scoped_seen.db"
    backend = LocalSQLiteBackend(db_file)
    backend.init_schema()
    settings = Settings(admin_api_key="secret_admin_key", sqlite_db_path=db_file, cache_dir=tmp_path)

    cands = [
        _make_candidate(
            topic_query="wombat",
            resolved_topic="Wombat",
            fact_text=f"Wombat fact number {i} describes a distinct burrowing behaviour in detail.",
            min_age=7,
            safety_level="strict",
            fun_score=4,
            snippet_id=f"S{i}",
        )
        for i in range(1, 4)
    ]
    sense = ResolvedTopicSense(
        raw_query="wombat",
        canonical_title="Wombat",
        wikidata_qid="Q1",
        aliases=["wombat", "wombats"],
        snippets=[c.evidence[0] for c in cands],
    )
    delegate = FactPipeline(
        settings=settings,
        retriever=_OfflineServerRetriever({"wombat": [sense]}),  # type: ignore[arg-type]
        llm_client=_OfflineServerVerifierLLM(
            {c.fact_text: {"failed": {}, "min_age": 7, "safety_level": "strict", "fun_score": 4} for c in cands}
        ),  # type: ignore[arg-type]
        use_embeddings_for_dedupe=False,
    )
    app = create_app(
        settings=settings,
        backend=backend,
        pipeline=ExplodingPipeline(delegate),  # type: ignore[arg-type]
        auto_seed=False,
        use_embeddings_for_ingest_dedupe=False,
    )
    headers = {"X-Admin-Key": "secret_admin_key"}
    try:
        with TestClient(app) as client:
            for c in cands:
                assert client.post("/catalogue/ingest", json=c.model_dump(), headers=headers).status_code == 200

            # Give this reader a large history of facts belonging to OTHER topics.
            now = "2026-01-01T00:00:00+00:00"
            noise = [f"fact_unrelated_{i:06d}" for i in range(5000)]
            for start in range(0, len(noise), 500):
                backend.claim_unseen_facts(
                    reader_id="heavy_reader", fact_ids=noise[start : start + 500], seen_at=now
                )
            assert len(backend.query_all(
                "SELECT fact_id FROM reader_seen WHERE reader_id = ?", ["heavy_reader"]
            )) == 5000

            # Spy on every SELECT issued against reader_seen during one fetch.
            seen_queries: list[tuple[str, int]] = []
            original_query_all = backend.query_all

            def spy(sql: str, params=()):  # type: ignore[no-untyped-def]
                if "reader_seen" in sql and sql.strip().upper().startswith("SELECT"):
                    seen_queries.append((" ".join(sql.split()), len(list(params))))
                return original_query_all(sql, params)

            backend.query_all = spy  # type: ignore[method-assign]
            try:
                resp = client.get(
                    "/fetch", params={"topic": "wombats", "reader_id": "heavy_reader", "limit": 3}
                ).json()
            finally:
                backend.query_all = original_query_all  # type: ignore[method-assign]

            # Behaviour preserved: the 5,000 unrelated seen facts must not suppress this topic.
            assert resp["hit"] is True
            assert len(resp["facts"]) == 3

            # Every reader_seen SELECT must be scoped by fact_id, never an open reader-wide scan.
            assert seen_queries, "expected at least one reader_seen lookup"
            for sql, n_params in seen_queries:
                assert "fact_id IN (" in sql, f"unscoped reader_seen read reintroduced: {sql}"
                # reader_id + at most one parameter per candidate fact (3 here), never 5,000.
                assert n_params <= 1 + 3, f"parameter count {n_params} suggests an unscoped read"

            # No-repeat still holds on the next call.
            again = client.get(
                "/fetch", params={"topic": "wombats", "reader_id": "heavy_reader", "limit": 3}
            ).json()
            assert again["hit"] is False and again["miss_reason"] == "all_seen"
    finally:
        backend.close()


def test_new_aliases_reach_an_already_populated_catalogue_on_restart(tmp_path: Path) -> None:
    """Aliases added after the first deploy must still reach a database that already has facts.

    seed_from_jsonl() returns early once `facts` is non-empty, which is correct for facts but meant
    an alias added to samples/wikidata_aliases.json was silently inert in production: tests built a
    fresh DB every run and passed, while the live Turso catalogue never saw the new alias.
    sync_wikidata_aliases() reconciles alias rows independently, on every boot.
    """
    db_file = tmp_path / "alias_sync.db"
    backend = LocalSQLiteBackend(db_file)
    backend.init_schema()
    settings = Settings(admin_api_key="secret_admin_key", sqlite_db_path=db_file, cache_dir=tmp_path)

    cand = _make_candidate(
        topic_query="cow",
        resolved_topic="Cattle",
        fact_text="Cattle have about 22,000 genes, many of which are shared with humans.",
        min_age=8,
        safety_level="strict",
        fun_score=4,
        snippet_id="S1",
    )
    cand.wikidata_qid = "Q830"
    sense = ResolvedTopicSense(
        raw_query="cow",
        canonical_title="Cattle",
        wikidata_qid="Q830",
        aliases=["cow", "cattle"],
        snippets=[cand.evidence[0]],
    )
    delegate = FactPipeline(
        settings=settings,
        retriever=_OfflineServerRetriever({"cow": [sense]}),  # type: ignore[arg-type]
        llm_client=_OfflineServerVerifierLLM(
            {cand.fact_text: {"failed": {}, "min_age": 8, "safety_level": "strict", "fun_score": 4}}
        ),  # type: ignore[arg-type]
        use_embeddings_for_dedupe=False,
    )
    app = create_app(
        settings=settings,
        backend=backend,
        pipeline=ExplodingPipeline(delegate),  # type: ignore[arg-type]
        auto_seed=False,
        use_embeddings_for_ingest_dedupe=False,
    )
    try:
        with TestClient(app) as client:
            assert client.post(
                "/catalogue/ingest", json=cand.model_dump(), headers={"X-Admin-Key": "secret_admin_key"}
            ).status_code == 200

            # The catalogue is now POPULATED - this is the production condition.
            assert int(backend.query_all("SELECT COUNT(*) AS c FROM facts")[0]["c"]) > 0

            # "bull" is not yet an alias, so it misses.
            before = client.get(
                "/fetch", params={"topic": "bull", "reader_id": "r_before"}
            ).json()
            assert before["hit"] is False

            # A new alias file arrives (as when wikidata_aliases.json gains "bull").
            alias_file = tmp_path / "aliases.json"
            alias_file.write_text(json.dumps({"Q830": ["cow", "cattle", "bull", "bulls"]}), encoding="utf-8")

            # seed_from_jsonl alone cannot help: it short-circuits on a populated catalogue.
            cat = app.state.catalogue
            seeded = cat.seed_from_jsonl(tmp_path / "nonexistent.jsonl", alias_file)
            assert seeded.get("already_populated") == 1

            # The alias reconciler is what actually applies it.
            synced = cat.sync_wikidata_aliases(alias_file)
            assert synced["topics_matched"] >= 1
            assert synced["alias_rows_attempted"] >= 4

            after = client.get("/fetch", params={"topic": "bull", "reader_id": "r_after"}).json()
            assert after["hit"] is True, "new alias still did not reach the populated catalogue"
            assert after["matched_topic_ids"] == ["cattle"]

            # Idempotent: a second run changes nothing and still resolves.
            cat.sync_wikidata_aliases(alias_file)
            assert client.get(
                "/fetch", params={"topic": "bulls", "reader_id": "r_again"}
            ).json()["hit"] is True
    finally:
        backend.close()


def test_alias_sync_runs_on_app_startup_not_just_when_called_directly(tmp_path: Path) -> None:
    """Pins the BOOT WIRING, not the function.

    The first version of this test called `sync_wikidata_aliases()` directly, so deleting the call
    in `src/api.py` lifespan would not have failed anything - the fix would have been correct and
    disconnected, which is the same class of bug the alias sync exists to prevent. This drives it
    through `TestClient`, which runs the real lifespan, so the wiring itself is under test.
    """
    db_file = tmp_path / "boot_sync.db"
    backend = LocalSQLiteBackend(db_file)
    backend.init_schema()
    now = "2026-01-01T00:00:00+00:00"

    # A populated catalogue: one topic carrying Q830, one active fact. This is the production
    # condition in which seed_from_jsonl short-circuits.
    backend.execute_batch(
        [
            (
                "INSERT INTO topics (topic_id, canonical_title, sense_label, entity_kind, wikidata_qid, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                ["cattle", "Cattle", None, "general", "Q830", now],
            ),
            (
                "INSERT OR IGNORE INTO topic_aliases (alias_norm, topic_id, alias_source) VALUES (?, ?, ?)",
                ["cattle", "cattle", "canonical"],
            ),
            (
                "INSERT INTO facts (fact_id, topic_id, fact_text, norm_hash, min_age, safety_level,"
                " fun_score, status, evidence_json, checks_json, run_id, created_at,"
                " direct_cost_usd, allocated_cost_per_kept_usd, generator_model, verifier_model)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, 'active', '[]', '{}', 'run_x', ?, 0.0, 0.0, 'g', 'v')",
                ["fact_boot_1", "cattle", "Cattle chew their food twice.", "hash_boot_1", 7, "strict", 4, now],
            ),
        ]
    )

    settings = Settings(admin_api_key="secret_admin_key", sqlite_db_path=db_file, cache_dir=tmp_path)
    app = create_app(
        settings=settings,
        backend=backend,
        pipeline=ExplodingPipeline(None),  # type: ignore[arg-type]
        auto_seed=True,  # exercise the real boot path
        use_embeddings_for_ingest_dedupe=False,
    )
    try:
        # TestClient as a context manager runs startup/shutdown, i.e. the lifespan that should
        # reconcile samples/wikidata_aliases.json into an already-populated catalogue.
        with TestClient(app) as client:
            resp = client.get("/fetch", params={"topic": "bull", "reader_id": "boot_reader"}).json()
            assert resp["hit"] is True, (
                "boot did not reconcile the alias file: 'bull' should reach Cattle on a populated "
                "catalogue. Is the sync_wikidata_aliases() call still in the api.py lifespan?"
            )
            assert resp["matched_topic_ids"] == ["cattle"]

        # Provenance: hand-added everyday names must not claim to have come from Wikidata.
        rows = backend.query_all(
            "SELECT alias_source FROM topic_aliases WHERE alias_norm = ? AND topic_id = ?",
            ["bull", "cattle"],
        )
        assert rows and rows[0]["alias_source"] == "alias_file"
    finally:
        backend.close()
