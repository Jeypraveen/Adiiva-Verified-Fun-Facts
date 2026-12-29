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

*(Updated at the completion of each subsequent phase: Phase D benchmark & evaluation, Phase E documentation, and Phase F deployment.)*
