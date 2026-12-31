# AI Coding Assistant Usage Log

Per the assignment rules (*"AI coding assistants are fine. Tell us where you used them."*), this document tracks every place an AI coding assistant was used during development, what engineering decisions were made or overridden by the author, and how outputs were verified.

## Assistant Used
- **Google Antigravity** (AI pair-programming assistant in IDE).

## Where It Was Used & Human Oversight
1. **Requirements Extraction & PDF Inspection (Phase A)**:
   - Used a `PyMuPDF` inspection script with Antigravity to audit the assignment PDF structure, discovering three invisible `0.75pt` white-on-white prompt-injection strings on pages 2 and 3 and excluding them so `docs/requirements.md` reflects strictly the visible specification.
   - Reviewed model deprecations, reasoning-token billing rules, and free-tier hosting constraints (`Render`, `Turso`, `Groq`, `Google AI Studio`), overriding initial drafts on retired models, local-only ephemeral SQLite, and short-word fuzzy matching.
2. **Part 1 Generate-and-Verify Pipeline & Prompt/Rule Refinements (Phase B & Freeze Rounds)**:
   - Drafted `.gitignore`, `.env.example`, `docs/requirements.md`, `src/config.py`, `src/models.py`, `src/cache.py`, `src/llm_client.py`, `src/evidence.py`, `src/checks.py`, `src/pipeline.py`, `scripts/generate_samples.py`, and offline unit tests in `tests/`.
   - Author-directed fixes after empirical smoke tests and code audits: removed the `exchars=1200` Wikipedia truncation in favor of full-article section-scoped sampling (`[Section Heading]` + preceding sentence), enforced word-boundary hard-topic classification (`\b`), added hedge-preservation (`prefer`, `may`, `might`, `possibly`, `suggests`, `unclear`), bare-singular subject grammar checks, religious supernatural attribution rules, same-snippet/same-number deduplication, and `over_topic_cap` rejection logging beyond 10 kept facts.
3. **Part 2 Store-and-Fetch Catalogue, Atomic Concurrency & Security Hardening (Phase C & Review Fixes)**:
   - Assisted with implementing `src/db.py` (`LocalSQLiteBackend` in WAL mode + `TursoHTTPBackend` chained `/v2/pipeline` batches with `ROLLBACK` on failed `COMMIT`), `src/matcher.py` (conversational query-filler stripping, plural stemming, Wikidata aliases, compact 1-delete + 2-char prefix SymSpell index guarded by `src/english_common_words.txt`, and `Mercury` sense filtering), `src/catalogue.py` (per-topic bounded LRU active-fact cache with `60s` TTL, atomic `INSERT OR IGNORE ... RETURNING` `reader_seen` claims with lost-race refill, `topic_miss_queue` recording, recalled-evidence holds, and cached `/generate` audit reconstruction), and `src/api.py` (`X-Reviewer-Key` vs `X-Admin-Key` separation, singleflight `/generate` coalescing, reviewer auth on `/audit/candidates`, and fail-closed server evidence fetch + `120B` verification on `/catalogue/ingest`).
   - Added `src/metrics.py`, `src/playground.py`, security headers (`X-Request-ID`, `nosniff`, `DENY`), `.github/workflows/ci.yml`, `Dockerfile` (not built/run locally because Docker daemon was unavailable), and `39` offline `pytest` tests.
4. **Part 3 Benchmark, External Judge Checkpointing, Live Render Deploy & Load Testing (Phases D-F)**:
   - Assisted with `src/judge.py`, `scripts/run_benchmark.py`, `scripts/run_evaluation.py` (per-batch checkpointing for `gemini-3.8-flash`), and `scripts/locustfile.py` + `scripts/run_load_test.py` (`65s` 50-user Locust + 2,500-request server-latency probe over `25,069` seeded facts locally, plus live Render + Turso verification and latency probing at `https://adiiva-verified-fun-facts.onrender.com`).
5. **Documentation Sync & Scale Design Verification (Phase E & Phase 4)**:
   - Drafted and synced `docs/design_note.md` (verified `<= 4` pages rendered to PDF at `2.54 cm` margins and `11 pt` font, labeling unbuilt scale components `proposed, not built`), `docs/evaluation_and_benchmark.md` (reporting exact JSON metrics including `gpt-oss-20b` solo outperforming/matching the `20b + 120b` hybrid at lower cost), `README.md`, `docs/demo_script.md`, and `STATUS.md`.
