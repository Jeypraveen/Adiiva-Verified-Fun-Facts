# AI Coding Assistant Usage Log

Per the assignment rules (*"AI coding assistants are fine. Tell us where you used them."*), this document tracks every place AI coding assistants were used during development, what engineering decisions were made or overridden by the author, and how outputs were verified.

## Assistants Used
- **Google Antigravity** (AI pair-programming assistant in IDE).
- **Claude Code (Opus)** (CLI/IDE assistant used during the 1 Jan 2027 regeneration, matching, integrity-test, and review-disclosure rounds).

## Where They Were Used & Human Oversight
1. **Requirements Extraction & PDF Inspection (Phase A)**:

   → Used a `PyMuPDF` inspection script with Antigravity to audit the assignment PDF structure, discovering three invisible `0.75pt` white-on-white prompt-injection strings on pages 2 and 3 and excluding them so `docs/requirements.md` reflects strictly the visible specification.

   → Reviewed model deprecations, reasoning-token billing rules, and free-tier hosting constraints (`Render`, `Turso`, `Groq`, `Google AI Studio`), overriding initial drafts on retired models, local-only ephemeral SQLite, and short-word fuzzy matching.
2. **Part 1 Generate-and-Verify Pipeline & Prompt/Rule Refinements (Phase B & Freeze Rounds)**:

   → Drafted `.gitignore`, `.env.example`, `docs/requirements.md`, `src/config.py`, `src/models.py`, `src/cache.py`, `src/llm_client.py`, `src/evidence.py`, `src/checks.py`, `src/pipeline.py`, `scripts/generate_samples.py`, and offline unit tests in `tests/`.

   → Author-directed fixes after empirical smoke tests and code audits: removed `exchars=1200` Wikipedia truncation in favor of full-article section-scoped sampling (`[Section Heading]` + preceding sentence), enforced word-boundary hard-topic classification (`\b`), added hedge-preservation (`prefer`, `may`, `might`, `possibly`, `suggests`, `unclear`), bare-singular subject grammar checks, religious supernatural attribution rules, same-snippet/same-number deduplication, and `over_topic_cap` rejection logging beyond 10 kept facts.
3. **Part 2 Store-and-Fetch Catalogue, Atomic Concurrency & Security Hardening (Phase C & Review Fixes)**:

   → Assisted with implementing `src/db.py` (`LocalSQLiteBackend` in WAL mode + `TursoHTTPBackend` chained `/v2/pipeline` batches with `ROLLBACK` on failed `COMMIT`), `src/matcher.py` (conversational query-filler stripping, irregular-plural table, NFKD diacritic folding, Wikidata alias reconciliation on boot, compact 1-delete + 2-char prefix SymSpell index guarded by `src/english_common_words.txt`, and `Mercury` sense filtering), `src/catalogue.py` (per-topic bounded LRU active-fact cache with `60s` TTL, candidate-scoped `reader_seen` lookup, atomic `INSERT OR IGNORE ... RETURNING` claims with lost-race refill, `topic_miss_queue` recording, recalled-evidence holds, and cached `/generate` audit reconstruction), and `src/api.py` (`X-Reviewer-Key` vs `X-Admin-Key` separation, singleflight `/generate` coalescing, reviewer auth on `/audit/candidates`, and fail-closed server evidence fetch + `120B` verification on `/catalogue/ingest`).

   → Added `src/metrics.py`, `src/playground.py`, security headers (`X-Request-ID`, `nosniff`, `DENY`), `.github/workflows/ci.yml`, `Dockerfile` (verified on Docker Desktop for Windows on 1 Jan 2027), and `90` offline `pytest` tests.
4. **Part 3 Benchmark, External Judge Checkpointing, Live Render Deploy & Load Testing (Phases D-F)**:

   → Assisted with `src/judge.py`, `scripts/run_benchmark.py`, `scripts/run_evaluation.py` (per-batch checkpointing for `gemini-3.8-flash`), and `scripts/locustfile.py` + `scripts/run_load_test.py` (`65s` 50-user Locust + 2,500-request server-latency probe over `25,069` seeded facts locally, plus live Render + Turso verification and latency probing at `https://adiiva-verified-fun-facts.onrender.com`).
5. **Rule Cleanup, 1 Jan Catalogue Regeneration, Live API Recalls & Final Doc Audit (31 Dec 2026 - 2 Jan 2027)**:

   → Removed example-specific goldfish and entanglement-jargon strings from `src/checks.py` (keeping sparkler-like dare patterns disclosed), added `\w*` word-ending matching to safety/jargon stems, added `scripts/check_sample_rules.py` and `scripts/probe_assignment_examples.py` (`results/example_probe_results.json`), added `reading_difficulty_age_floor`, `scripts/score_regeneration.py`, and `scripts/probe_topic_safety.py`, regenerated `samples/ten_topics.jsonl` (`63` kept, `54` rejected) with complete `gemini-3.8-flash` evaluation (`results/evaluation_results.json`), recalled **`19` facts on the live API** (`5` automated-judge via `scripts/recall_judge_flagged.py` + `14` external-human-review via `scripts/recall_external_review_flagged.py`, leaving `44` active facts served), verified `docs/design_note.md` renders to `4 pages` on both Letter and A4 at `11 pt` / `2.54 cm`, and tightened `tests/test_results_integrity.py` against prose-vs-JSON drift.
