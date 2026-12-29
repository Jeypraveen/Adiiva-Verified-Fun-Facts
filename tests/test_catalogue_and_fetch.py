"""Comprehensive offline tests for Part 2: Store & Fetch, Matcher, Dedupe, Recall, Audit & Restart Survival."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from src.api import create_app
from src.config import PROJECT_ROOT, Settings
from src.db import LocalSQLiteBackend
from src.models import CheckVerdict, EvidenceSnippet, FactCandidateRecord, SevenChecks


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
                snippet_id="S1",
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


class ExplodingPipeline:
    """Guarantees GET /fetch never touches the LLM pipeline."""

    def run_topic(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("GET /fetch MUST NEVER invoke the LLM pipeline!")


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
    settings = Settings(admin_api_key="secret_admin_key", sqlite_db_path=db_file)
    app = create_app(
        settings=settings,
        backend=backend,
        pipeline=ExplodingPipeline(),  # type: ignore[arg-type]
        auto_seed=False,
        use_embeddings_for_ingest_dedupe=False,
    )
    headers = {"X-Admin-Key": "secret_admin_key"}
    try:
        with TestClient(app) as client:
            c1 = _make_candidate(
                topic_query="wombat",
                resolved_topic="Wombat",
                fact_text="Wombats make cube-shaped poo that does not roll off rocks.",
                min_age=6,
                safety_level="standard",
                fun_score=5,
            )
            c2 = _make_candidate(
                topic_query="wombat",
                resolved_topic="Wombat",
                fact_text="Baby wombats stay inside a backward-facing pouch so dirt stays out.",
                min_age=7,
                safety_level="strict",
                fun_score=4,
            )
            c3 = _make_candidate(
                topic_query="wombat",
                resolved_topic="Wombat",
                fact_text="Wombat teeth grow continuously throughout life to handle tough grasses.",
                min_age=10,
                safety_level="strict",
                fun_score=3,
            )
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
    app1 = create_app(
        settings=Settings(admin_api_key="secret_admin_key", sqlite_db_path=db_file),
        backend=b1,
        pipeline=ExplodingPipeline(),  # type: ignore[arg-type]
        auto_seed=False,
        use_embeddings_for_ingest_dedupe=False,
    )
    with TestClient(app1) as c_app1:
        f_orig = _make_candidate(
            topic_query="octopus",
            resolved_topic="Octopus",
            fact_text="Octopuses have three hearts.",
            fun_score=5,
        )
        f_second = _make_candidate(
            topic_query="octopus",
            resolved_topic="Octopus",
            fact_text="Octopuses have eight arms lined with suction cups.",
            fun_score=4,
        )
        f_near_dup = _make_candidate(
            topic_query="octopus",
            resolved_topic="Octopus",
            fact_text="Octopus hearts: three of them.",
            fun_score=4,
        )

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
        audits = c_app1.get("/audit/candidates", params={"decision": "refused_duplicate"}).json()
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
