# Verified Fun Facts at Scale

An evidence-grounded pipeline (**Part 1**), low-latency durable catalogue & fetch service (**Part 2**), and multi-model benchmark & evaluation suite (**Part 3**) generating true, safe, standalone fun facts ($\le 140$ characters) for readers aged **6 to 12**.

---

## Key Measured Highlights
- **All-In Generation & Verification Cost**: **`$0.1623` per 1,000 kept facts** across 10 diverse sample topics (`$0.1900 / 1,000` on the 8-topic hard-case benchmark) — **2.6$\times$–3.1$\times$ under the `$0.50` constraint**, including all rejected candidates, thin topics, and internal reasoning tokens.
- **External Cross-Provider Judge Agreement (`gemini-3.8-flash`)**: **`92.65%` (`63/68`)** True & Safe agreement on kept facts and **`88.89%`** Recall on real non-duplicate rejected candidates (zero manual human labelling). Note that [samples/ten_topics.jsonl](file:///c:/PRO-CERT/Adiiva/samples/ten_topics.jsonl) and the judge-agreement numbers come from the pipeline before Fix 1 (`temperature=0.1`, unbatched verifier), whereas Fix 1 (`temperature=0.0`, batched verifier with missing-verdict retry) was validated by the separate `Run A` versus `Run B` rerun, whose overlap (`97.44%` symmetric, `100.0%` directional) is a semantic measure (`cosine >= 0.78`) on 3 topics.
- **Fetch Throughput & Server Latency**: **`1,826.4 RPS`** sustained on a single Uvicorn worker under 50-user Locust load (`0.00%` failures), with **server-measured `p50 = 0.152 ms`, `p95 = 0.953 ms`, `p99 = 12.996 ms`** (`< 50 ms` target; unknown-topic misses take `0.037 ms` p99).
- **Restart-Durable State**: Supports local `sqlite3` (WAL mode) out of the box and **Turso Cloud SQLite** via `TURSO_DATABASE_URL` so per-reader seen history and recall tombstones survive container spin-downs and restarts.

---

## Repository Map
- [docs/requirements.md](file:///c:/PRO-CERT/Adiiva/docs/requirements.md) — Visible specification source of truth.
- [docs/design_note.md](file:///c:/PRO-CERT/Adiiva/docs/design_note.md) — $\le 4$-page Design Note (Parts 1 & 2 diagram, design rationale, 50M-fact scale architecture & monthly cost with/without Batch, trade-offs).
- [docs/evaluation_and_benchmark.md](file:///c:/PRO-CERT/Adiiva/docs/evaluation_and_benchmark.md) — Measured Precision/Recall judge agreement, stage-by-stage cost breakdown, fetch load-test report, 4-model benchmark, and *"What does not work yet"*.
- [docs/demo_script.md](file:///c:/PRO-CERT/Adiiva/docs/demo_script.md) — $\le 5$-minute walkthrough script.
- [AI_USAGE.md](file:///c:/PRO-CERT/Adiiva/AI_USAGE.md) — Full disclosure of AI coding assistant usage and human overrides.
- [samples/ten_topics.jsonl](file:///c:/PRO-CERT/Adiiva/samples/ten_topics.jsonl) — 94-line JSONL output (`68` kept, `26` rejected) across 10 topics (`octopus`, `volcanoes`, `the moon`, `Mercury`, `Godzilla`, `Ganesha`, `fireworks`, `cow`, `Lionel Messi`, `Pterostichus ebeninus`).
- `results/` — Reproducible measured outputs ([benchmark_results.json](file:///c:/PRO-CERT/Adiiva/results/benchmark_results.json), [evaluation_results.json](file:///c:/PRO-CERT/Adiiva/results/evaluation_results.json), [load_test_results.json](file:///c:/PRO-CERT/Adiiva/results/load_test_results.json)).
- `src/` — Core implementation (`config.py`, `models.py`, `cache.py`, `llm_client.py`, `evidence.py`, `checks.py`, `pipeline.py`, `db.py`, `matcher.py`, `catalogue.py`, `api.py`).
- `tests/` — 21 offline unit and artifact-integrity tests (`pytest`).

---

## Setup & Running Locally

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure `.env`
Copy `.env.example` to `.env` (gitignored):
```bash
cp .env.example .env
```
Variables in `.env`:
- `GROQ_API_KEY`: Required only for live Part 1 generation/benchmark calls (**never** used by `GET /fetch` or offline tests).
- `GEMINI_API_KEY`: Required only for Part 3 secondary benchmark (`gemini-3.5-flash-lite`) and external evaluation judge (`gemini-3.8-flash`).
- `TURSO_DATABASE_URL` & `TURSO_AUTH_TOKEN`: Optional locally (when empty, the server uses local `data/catalogue.db` in SQLite WAL mode); set in production so recalls and `reader_seen` persist across container restarts.
- `ADMIN_API_KEY`: Protects admin-only mutations (`POST /catalogue/ingest`, `POST /facts/{id}/recall`) and admin `POST /generate` calls via `X-Admin-Key`.
- `REVIEWER_API_KEY`: Separate reviewer access key accepted **only** on `POST /generate` (via `X-Reviewer-Key`, capped by `REVIEWER_MAX_GENERATES_PER_HOUR=3` and `REVIEWER_MAX_GENERATES_PER_DAY=10`, with cached/catalogued topics returning immediately without LLM calls).

### 3. Run Offline Tests (No API Keys or Internet Required)
```bash
python -m pytest -v
```

### 4. Start the Catalogue & Pipeline API Server
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```
On first boot, if the database is empty, it automatically seeds the verified catalogue from `samples/ten_topics.jsonl` and `samples/wikidata_aliases.json`.

Example API calls:
```bash
# Health & active catalogue stats
curl "http://127.0.0.1:8000/healthz"

# Fetch facts (synonym "cow" -> Cattle, best first, per-reader no-repeat)
curl "http://127.0.0.1:8000/fetch?topic=cow&reader_id=reader_1&age_band=6-8&strictness=strict&limit=3"

# Fetch with 1-letter short-word misspelling ("cwo" -> Cattle) or ambiguous sense ("Mercury")
curl "http://127.0.0.1:8000/fetch?topic=cwo&reader_id=reader_2"
curl "http://127.0.0.1:8000/fetch?topic=Mercury&sense=planet&reader_id=reader_2"

# Audit any stored fact's evidence, 7 checks, cost, and recall history
curl "http://127.0.0.1:8000/facts/<FACT_ID>/audit"

# Recall (pull) a wrong fact immediately with a recorded reason (requires X-Admin-Key)
curl -X POST "http://127.0.0.1:8000/facts/<FACT_ID>/recall" \
  -H "X-Admin-Key: change_me_before_deploy" \
  -H "Content-Type: application/json" \
  -d '{"reason": "Incorrect detail spotted during review"}'

# Generate & verify a new topic as a reviewer (X-Reviewer-Key; 3/hour & 10/day quota cap; cached topics return immediately)
curl -X POST "http://127.0.0.1:8000/generate" \
  -H "X-Reviewer-Key: change_me_reviewer_key_before_deploy" \
  -H "Content-Type: application/json" \
  -d '{"topic": "honeybee", "ingest": true}'
```

### 5. Reproduce Samples, Benchmark, Evaluation & Load Test
```bash
# Zero-token preflight token estimate across the 10 sample topics
python -m scripts.generate_samples --dry-run

# Run local Uvicorn + headless Locust + 2,500-request server-p99 load test (0 LLM tokens)
python -m scripts.run_load_test

# Reproduce Part 3 multi-model benchmark and Deliverable #6 evaluation (uses disk cache if present)
python -m scripts.run_benchmark
python -m scripts.run_evaluation
```

---

## Complete Technology, Model, Provider & AI Assistant Disclosure

Per the assignment rules (*"Any language, framework, database, model or provider. Name each one. AI coding assistants are fine. Tell us where you used them."*):

- **Language**: Python `3.13` (`3.11+` compatible).
- **Web Framework & Validation**: `FastAPI`, `Uvicorn`, `Pydantic v2`, `httpx`, `python-dotenv`.
- **Databases & Storage**:
  - **Python built-in `sqlite3` (WAL mode)** for local runs, load testing, and offline `pytest`.
  - **Turso (`libSQL` Cloud SQLite, Free Tier)** over `/v2/pipeline` HTTPS for restart-durable deployed storage.
- **Local NLP, Fuzzy Indexing & Load Testing**:
  - `fastembed` + `onnxruntime` running **`BAAI/bge-small-en-v1.5`** (quantized CPU ONNX embeddings for `$0` semantic near-duplicate detection).
  - `RapidFuzz` (`DamerauLevenshtein`) paired with an in-memory **SymSpell** symmetric-delete index for typo matching.
  - `Locust` (`2.49`) + `pytest` (`8.3`).
- **External Evidence APIs**: **Wikidata MediaWiki API** (`wbsearchentities`, `wbgetentities`) and **English Wikipedia MediaWiki API** (`extracts`, `opensearch`).
- **LLM Providers & Models**:
  - **Groq (`api.groq.com`)**:
    - `openai/gpt-oss-20b` — Primary pipeline candidate generator (and solo-model benchmark participant).
    - `openai/gpt-oss-120b` — Primary pipeline batched 7-check verifier.
    - `qwen/qwen3.8-27b` — Part 3 benchmark participant.
  - **Google AI Studio / Gemini Developer API (`generativelanguage.googleapis.com`)**:
    - `gemini-3.5-flash-lite` — Part 3 secondary-provider benchmark participant.
    - `gemini-3.8-flash` — Strictly external evaluation judge (*"judge agreement"*, never used inside the pipeline).
- **Hosting Platform (Deployed URL)**: **Render** (Free Web Service; sleeps after 15 idle minutes unless kept warm, with durable state stored externally in Turso Cloud SQLite).
- **AI Coding Assistant**: **Google Antigravity** was used across PDF forensic inspection, scaffolding, module implementation, test generation, and documentation drafting under line-by-line author review and empirical overrides; see [AI_USAGE.md](file:///c:/PRO-CERT/Adiiva/AI_USAGE.md) for the phase-by-phase breakdown.

---

## Current Limitations Summary
See Section 3 of [docs/evaluation_and_benchmark.md](file:///c:/PRO-CERT/Adiiva/docs/evaluation_and_benchmark.md) for full details:
1. Uncached `gpt-oss-120b` reasoning spikes on large (>10 candidate) batches can hit `max_output_tokens=1800` and fail closed.
2. `fun_score >= 3` admits accurate/safe encyclopedic facts (`fun_score=3`) that a stricter `>= 4` threshold would filter out.
3. Deterministic religious/fiction regexes occasionally over-reject purely physical or art-history facts about deities/fictional icons.
4. High-cosine facts sharing both subject and count (e.g., two different awards both won `"eight"` times) can trigger false semantic-duplicate refusal.
5. Wikidata child items (`"bull"` under `"Cattle"`) are not auto-traversed yet, and Render's free web container spins down after 15 minutes of complete idle traffic (`~50–60s` cold wake, though all data persists in Turso).
