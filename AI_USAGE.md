# AI Coding Assistant Usage Log

Per the assignment rules (*"AI coding assistants are fine. Tell us where you used them."*), this document tracks every place an AI coding assistant was used during development, what engineering decisions were made or overridden by the author, and how outputs were verified.

## Assistant Used
- **Google Antigravity** (AI pair-programming assistant in IDE).

## Where It Was Used & Human Oversight
1. **Requirements Extraction & PDF Inspection (Phase A / Step 1)**:
   - Used a `PyMuPDF` inspection script with Antigravity to audit the assignment PDF structure, discovering three invisible `0.75pt` white-on-white prompt-injection strings on pages 2 and 3 and excluding them so `docs/requirements.md` reflects strictly the visible specification.
   - Reviewed model deprecations, reasoning-token billing rules, and free-tier hosting constraints (`Render`, `Turso`, `Groq`, `Google AI Studio`), overriding initial drafts on retired models, local-only ephemeral SQLite, and short-word fuzzy matching.
2. **Repository Scaffolding & Part 1 Generate-and-Verify Pipeline (Phase B)**:
   - Drafted `.gitignore`, `.env.example`, and `docs/requirements.md` from visible specification text only.
   - Assisted with implementing `src/config.py`, `src/models.py`, `src/cache.py`, `src/llm_client.py`, `src/evidence.py`, `src/checks.py`, `src/pipeline.py`, `scripts/generate_samples.py`, and offline unit tests in `tests/`.
   - Author-directed refinements after inspecting real smoke-test and 10-topic outputs: added plural singularization in Wikidata search (`"volcanoes"` $\rightarrow$ `Volcano`), Wikipedia disambiguation-page check (`"Godzilla"` vs `"Mercury"`), Wikipedia lead-sentence deity detection (`"Ganesha"`), single-sentence Flesch-Kincaid threshold calibration, and child-safety reproductive-term filtering.

3. **Part 2 Store-and-Fetch Catalogue & FastAPI Endpoints (Phase C)**:
   - Assisted with implementing `src/db.py` (`LocalSQLiteBackend` in WAL mode + `TursoHTTPBackend` over `/v2/pipeline` with batched single-round-trip reads/writes), `src/matcher.py` (plural stemming + Wikidata synonym aliases + SymSpell delete-indexed fuzzy matching for 1-letter short-word typos guarded by a valid-word lexicon + multi-sense ambiguity resolution), `src/catalogue.py` (L1 topic/fact/reader-seen write-through cache, near-duplicate refusal on ingest, recall tombstones with recorded reasons, full audit trail), `src/api.py` (zero-LLM `/fetch` path and `X-Admin-Key` + rate-limit protection on `/generate`), and `tests/test_catalogue_and_fetch.py`.
   - Verified restart durability of `reader_seen` and `fact_recalls` against both local SQLite and live Turso Cloud SQLite (`aws-us-east-1.turso.io`).

4. **Part 3 Multi-Model Benchmark, Judge-Agreement Evaluation & Load Test (Phase D)**:
   - Assisted with writing `scripts/run_benchmark.py` (comparing `gpt-oss-20b + gpt-oss-120b`, `gpt-oss-20b` solo, `qwen/qwen3.8-27b`, and `gemini-3.5-flash-lite`), `scripts/run_evaluation.py` (`gemini-3.8-flash` blind external judge-agreement audit across all 94 real sample candidates, stage-by-stage cost breakdown, and 3-topic live uncached rerun overlap), `scripts/locustfile.py` + `scripts/run_load_test.py` (headless Locust + 2,500-request async server-p99 measurement), and `tests/test_results_integrity.py`.
   - Fixed bare JSON array parsing (`[...]`) for `gemini-3.5-flash-lite` responses in `src/llm_client.py` and documented Google AI Studio Free Tier daily quota (`429`) behaviour on `gemini-3.8-flash`.

5. **Documentation, Design Note & Demo Script (Phase E)**:
   - Assisted with drafting `docs/design_note.md` ($\le 4$ pages, including the Parts 1 & 2 Mermaid architecture diagram, 50M-fact scale cost projection with and without Batch, trade-offs, and the 1-line invisible-text disclosure), `docs/evaluation_and_benchmark.md`, `docs/demo_script.md`, and `README.md` (with full stack, model, provider, and AI assistant disclosure).

6. **Post-Evaluation Hardening & Render Free Deployment Prep (Fixes 1–3 / Phase F)**:
   - **Fix 1**: Assisted with reproducing mid-stream verifier JSON truncation offline and implementing `verifier_batch_size=7`, `max_output_tokens=3200`, partial-verdict JSON salvage, targeted missing-candidate retries, explicit `verifier_incomplete` fail-closed rejections, `temperature=0.0`, and canonical pre-verification candidate ordering (`97.44%` symmetric live uncached `Run A` vs `Run B` overlap).
   - **Fix 2**: Added a separate `REVIEWER_API_KEY` accepted strictly on `POST /generate` (keeping recall/ingest `ADMIN_API_KEY`-only), 0-LLM immediate responses on cached/catalogued topics, `80`-char topic cap, and configurable per-key hourly (`3/h`) / daily (`10/d`) limits with UTC reset timestamps on `429`.
   - **Fix 3**: Authored `render.yaml` (`virginia` / `us-east`, Python `3.12.8`, `--workers 1`, `/healthz` healthcheck, `sync: false` secrets), keep-warm documentation (`cron-job.org`), and honest free-tier sleep/restart disclosures.

7. **Production Hardening (post-Fix 3)** — done with a different model in the same assistant (Claude Sonnet 5.5 inside Google Antigravity) after the Gemini model quota ran low:
   - Added `src/metrics.py`, `src/playground.py` (HTML playground), a pure-ASGI security-header / `X-Request-ID` middleware, one-retry Turso transport resilience, idempotent recall, `503` + quota refund on upstream `/generate` failure, `.github/workflows/ci.yml`, `Dockerfile` / `.dockerignore`, and `tests/test_hardening.py`.
   - Verified by the offline test suite (`28 passed`). The Docker image was **not** built or run (Docker daemon unavailable at the time).
