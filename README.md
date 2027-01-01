# Verified Fun Facts at Scale

An evidence-grounded pipeline (**Part 1**), low-latency durable catalogue & fetch service (**Part 2**), and multi-model benchmark & evaluation suite (**Part 3**) generating short standalone fun facts (`<= 140` characters) for readers aged **6 to 12**.

---

## Sample Output (First 5 Topics, Best-Ranked Kept Fact Each, Unedited)

Selected by a fixed rule, not by quality: the first (best-ranked) kept line for each of the first five topics in [samples/ten_topics.jsonl](samples/ten_topics.jsonl). Every kept fact carries its evidence quote, all 7 check verdicts, and its cost in the JSONL. The last column is what the independent `gemini-3.8-flash` judge said ([results/evaluation_results.json](results/evaluation_results.json)); judge agreement is not ground truth.

| Topic | Kept fact | fun / min age | Cited evidence | Judge |
| :--- | :--- | :---: | :--- | :--- |
| octopus | Some octopus species live as deep as 2,000 m near hydrothermal vents. | 4 / 8 | Wikipedia *Octopus* `S7` [Distribution and habitat] | no disagreement |
| volcanoes | Venus’s surface is 90% basalt, showing volcanoes shaped much of the planet. | 4 / 9 | Wikipedia *Volcano* `S12` [Volcanoes on other celestial bodies] | no disagreement |
| the moon | Ancient people may have used the Moon's phases to keep time in cave paintings 40,000 years ago. | 4 / 10 | Wikipedia *Moon* `S10` [Pre-telescopic observation] | failed `clear_on_its_own` (awkward phrasing) |
| Mercury | The metal element mercury is also called quicksilver. | 4 / 7 | Wikipedia *Mercury (element)* `S2` [Lead] | failed `fun` (basic alternate name) |
| Godzilla | Godzilla first appeared in the 1954 film directed by Ishīrō Honda. | 4 / 7 | Wikipedia *Godzilla* `S1` [Lead] | failed `fun` (basic trivia) |

Three of these five were flagged by the judge, which matches the overall picture: `62 / 69` kept facts agree on true and safe, but only `24 / 69` agree on all six content checks.

---

## Key Measured Highlights
- **All-In Generation & Verification Cost**: **`$0.3406` per 1,000 kept facts** across the 10 sample topics ([samples/ten_topics_run_summary.json](samples/ten_topics_run_summary.json)) and **`$0.3109` per 1,000 kept facts** on the 8-topic benchmark (`$0.1756 / 1,000` with `openai/gpt-oss-20b` solo) - under the **`$0.50` per 1,000** constraint, including all rejected candidates, thin topics, and internal reasoning tokens.
  - **This is an imputed figure, not money billed.** Both runs executed on Groq and Google AI Studio **free tiers, which bill `$0`**. Every cost in this repository is computed from the published paid on-demand rates tabulated in [src/config.py](src/config.py) (`MODEL_PRICING_PER_1M_USD`, rates verified 29 Dec 2026), so the numbers stay auditable rather than reporting a misleading `$0`.
  - **Headroom is thinner than the average suggests.** `$0.3406` is a mean over 10 topics whose per-topic cost ranges from `$0.2408 / 1,000` (`fireworks`) to **`$0.7742 / 1,000` (`cow`, which already exceeds the `$0.50` cap)** - a `3.2x` spread. Because cost per kept fact is driven by how many facts a topic yields, the cap is breached once the mean falls below **`4.70` kept facts per topic**; these 10 topics averaged `6.9`. A realistic 1M-topic mix contains far more thin topics (see *Pterostichus ebeninus*: `$0.000158` spent, `0` kept), so **the `$0.50` constraint is demonstrated on this sample, not established at the 1M-topic scale in Constraints.**
- **External Cross-Provider Judge Agreement (`gemini-3.8-flash`)**: On [samples/ten_topics.jsonl](samples/ten_topics.jsonl) (`69 / 69` kept facts audited), **`89.86%` (`62 / 69`)** True & Safe agreement and **`34.78%` (`24 / 69`)** All-6-Checks agreement (`fun` strictness accounts for most disagreements), with **`66.67%` (`24 / 36`)** Recall, computed as `TP / (TP + FN)` where `TP = 24` kept facts the judge agrees pass all six checks and `FN = 12` judge-approved facts the pipeline rejected, over the `36 / 40` audited non-duplicate rejected candidates (`4` remaining in checkpoint; facts that were never drafted are invisible to this number), and **`80.83%` directional (`82.83%` symmetric)** live uncached `Run A` vs `Run B` overlap ([results/evaluation_results.json](results/evaluation_results.json)). **Pre-recall measurement note**: `samples/ten_topics.jsonl` and these published precision figures describe the pipeline output set **before** the post-audit live API recalls ([scripts/recall_judge_flagged.py](scripts/recall_judge_flagged.py) recalled `7` facts on the live service with reason `"external judge: <failed check>"` for automated judge failures on `true`, `safe`, or `neutral`, leaving the 1 `cow` `"very active"` fact active to be recalled live in the demo).
- **Fetch Throughput & Server Latency ([results/load_test_results.json](results/load_test_results.json))**:
  - **These figures predate the scoped `reader_seen` lookup** and have not been re-measured since: the load test needs a local run and was not repeated before submission, so treat them as describing the previous fetch path. The change narrows a per-request read from the reader's whole history to the candidate facts, so it should not have made latency worse, but that is reasoning, not measurement. A 130-request spot check against the live service on 31 Dec saw `p50 = 26-28 ms` with a `p99` of `85-111 ms`, well above the `44.849 ms` recorded in the 30-request probe below - free-tier tail variance, measured on both the `reader_seen` path and the unknown-topic path that never touches it.
  - **Local `65s` Large-Catalogue Load Test** (`25,069` active facts across `511` topics, crossing the `60s` cache TTL): **server-measured `p50 = 0.160 ms`, `p95 = 1.857 ms`, `p99 = 34.941 ms`** (queued unknown-topic misses `29.341 ms` p99) was measured in the `2,500`-request probe at **`381.1 RPS`**; the same probe's **client-side `p99 = 585.1 ms`** (`p50 = 86.6 ms`, load generator on the same machine) is the latency a caller saw. The **`1,411.7 RPS`** 50-user Locust run (`91,869` requests, `0.00%` failures) measured **only client latency (`p99 = 95.0 ms`)**. **`2,000 RPS` was not reached** on the single-worker prototype.
  - **Live Deployed Service Probe** (`https://adiiva-verified-fun-facts.onrender.com`, Render Free Virginia + Turso Cloud SQLite, `30` warm requests, `0` errors): **server-measured `p50 = 21.272 ms`, `p95 = 39.326 ms`, `p99 = 44.849 ms`** (`< 50 ms` target; with only `30` requests the p99 equals the maximum; WAN client HTTPS RTT `p50 = 323.7 ms`, `p99 = 844.9 ms`).
- **Restart-Durable State**: Supports local `sqlite3` (WAL mode) out of the box and **Turso Cloud SQLite** via `TURSO_DATABASE_URL` so atomic `reader_seen` claims, `topic_miss_queue` counts, and recall tombstones survive container restarts.

---

## Deployed API & How Reviewers Use It

- **Public GitHub Repository**: https://github.com/Jeypraveen/Adiiva-Verified-Fun-Facts
- **Deployed Base URL**: https://adiiva-verified-fun-facts.onrender.com *(OpenAPI interactive docs: https://adiiva-verified-fun-facts.onrender.com/docs)*
- **Public Read & Health Endpoints (No API Key, Zero LLM Calls)**:
  - `GET https://adiiva-verified-fun-facts.onrender.com/healthz` - Public health and active-catalogue summary (`status`, `backend`, `topics`, `active_facts`, `queued_misses`).
  - `GET https://adiiva-verified-fun-facts.onrender.com/fetch?topic=octopus&reader_id=reviewer_1&age_band=9-12&strictness=standard&limit=3` - Serves ranked unseen facts from in-RAM matcher + per-topic LRU cache + Turso (`fastembed` and LLMs are never loaded on `/fetch`).
  - `GET https://adiiva-verified-fun-facts.onrender.com/facts/<FACT_ID>/audit` - Publicly inspect a stored fact's Wikipedia/Wikidata evidence quotes, all 7 check verdicts, cost, and recall history.
- **Authenticated Audit & Reviewer Generation Endpoints (`X-Reviewer-Key` or `X-Admin-Key`)**:
  - `GET https://adiiva-verified-fun-facts.onrender.com/audit/candidates?limit=20` - Inspect stored kept/rejected candidate audit rows (requires `X-Reviewer-Key` or `X-Admin-Key`; returns `401` unauthenticated).
  - `POST https://adiiva-verified-fun-facts.onrender.com/generate` - Pass the reviewer key (provided in the submission email) in `X-Reviewer-Key` (`topic` max `80` chars).
  - **Cached / already-catalogued topics return immediately** (`"cached_result": true`, including stored rejected candidates and cost, `0` LLM calls, `0` quota spent), and concurrent requests for the same new topic share one singleflight pipeline run.
  - **Reviewer-key rate limit** (protecting shared Groq free-tier quotas): **`3` new uncached topic generations per hour** and **`10` per day** per key (plus a `5/minute` burst guard). Exceeding a limit returns HTTP `429` with `Retry-After` and the UTC reset timestamp.
  - **Admin-only mutations**: `POST /facts/{id}/recall` and `POST /catalogue/ingest` (which ignores caller quotes, fetches authoritative wiki evidence on the server, and runs the `120B` verifier fail-closed) accept **only** `ADMIN_API_KEY` (`X-Admin-Key`).

### Hosting Note (Free-Tier Sleep and Restart Disclosure)
The service runs on **Render Free** (`512 MB` RAM) backed by **Turso Free** (`aws-us-east-1`). Render Free instances spin down after **15 minutes without traffic**, so a cold first request can wait roughly **50-60 seconds**, and Render may restart a Free container at any time. All facts, recall tombstones, audit records, and `reader_seen` claims live in Turso and survive any restart. Secrets (`GROQ_API_KEY`, `GEMINI_API_KEY`, `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN`, `ADMIN_API_KEY`, `REVIEWER_API_KEY`) are set only in Render's environment settings; `.env.example` lists the names.

---

## Repository Map
- [docs/requirements.md](docs/requirements.md) - Visible specification source of truth.
- [docs/design_note.md](docs/design_note.md) - `<= 4`-page Design Note (Parts 1 & 2 Mermaid diagram, design choices, proposed 50M-fact scale architecture & monthly cost with/without Batch, trade-offs).
- [docs/evaluation_and_benchmark.md](docs/evaluation_and_benchmark.md) - Measured Precision/Recall judge agreement, stage-by-stage cost breakdown, local `65s` + live load-test report, 4-model benchmark, and *"What Does Not Work Yet"*.
- [docs/demo_script.md](docs/demo_script.md) - `<= 5`-minute walkthrough script.
- [AI_USAGE.md](AI_USAGE.md) - Full disclosure of AI coding assistant usage and human overrides.
- [samples/ten_topics.jsonl](samples/ten_topics.jsonl) - `111`-line JSONL output (`69` kept, `42` rejected) across 10 topics (`octopus`, `volcanoes`, `the moon`, `Mercury`, `Godzilla`, `Ganesha`, `fireworks`, `cow`, `Lionel Messi`, `Pterostichus ebeninus`), summarized in [samples/ten_topics_run_summary.json](samples/ten_topics_run_summary.json).
  - **Why 9 topic names appear in the JSONL lines, not 10**: the 10th topic, *Pterostichus ebeninus* (an obscure ground beetle), resolved to a single Wikidata description line ("species of insect"). The generator returned **0 candidates** rather than padding, so it contributes **0 JSONL lines** (`0` kept, `0` rejected; `$0.000158` / `891` tokens logged in [samples/ten_topics_run_summary.json](samples/ten_topics_run_summary.json)).
- `results/` - Reproducible measured outputs ([results/benchmark_results.json](results/benchmark_results.json), [results/evaluation_results.json](results/evaluation_results.json), [results/load_test_results.json](results/load_test_results.json)).
- `src/` - Core implementation (`config.py`, `models.py`, `cache.py`, `llm_client.py`, `evidence.py`, `checks.py`, `judge.py`, `pipeline.py`, `db.py`, `matcher.py`, `catalogue.py`, `metrics.py`, `playground.py`, `api.py`).
- `tests/` - `85` offline unit, hardening, security, and artifact-integrity tests (`pytest`).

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
- `GROQ_API_KEY`: Required only for live Part 1 generation, server-verified `/catalogue/ingest`, or benchmark calls (**never** used by `GET /fetch` or offline tests).
- `GEMINI_API_KEY`: Required only for Part 3 secondary benchmark (`gemini-3.5-flash-lite`) and external evaluation judge (`gemini-3.8-flash`).
- `TURSO_DATABASE_URL` & `TURSO_AUTH_TOKEN`: Optional locally (when empty, uses local `data/catalogue.db` in SQLite WAL mode); set in production so recalls and `reader_seen` persist across container restarts.
- `ADMIN_API_KEY`: Protects admin-only mutations (`POST /catalogue/ingest`, `POST /facts/{id}/recall`) and admin `/generate` or `/audit/candidates` calls via `X-Admin-Key`.
- `REVIEWER_API_KEY`: Separate reviewer access key accepted on `POST /generate` and `GET /audit/candidates` (via `X-Reviewer-Key`, capped at `3/hour` and `10/day` for uncached topic generations).

### 3. Run Offline Tests (85 Tests, No API Keys or Internet Required)
```bash
python -m pytest -v
```

### 4. Start the Catalogue & Pipeline API Server
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```
On first boot, if the database is empty, it seeds the verified catalogue from `samples/ten_topics.jsonl` and `samples/wikidata_aliases.json`. Fact seeding is skipped once the catalogue is populated, so `samples/wikidata_aliases.json` is additionally reconciled into `topic_aliases` on **every** boot (`sync_wikidata_aliases`, `INSERT OR IGNORE`, never deletes) - otherwise an alias added after the first deploy would stay correct in the file and inert in the live database.

Example API calls:
```bash
# Health & active catalogue stats
curl "https://adiiva-verified-fun-facts.onrender.com/healthz"

# Fetch facts (synonym "cow" -> Cattle, best first, atomic per-reader no-repeat)
curl "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=cow&reader_id=reader_1&age_band=6-8&strictness=strict&limit=3"

# Fetch with 1-letter short-word misspelling ("cwo" -> Cattle) or ambiguous sense ("Mercury")
curl "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=cwo&reader_id=reader_2"
curl "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=Mercury&sense=planet&reader_id=reader_2"

# Audit any stored fact's evidence, 7 checks, cost, and recall history (public)
curl "https://adiiva-verified-fun-facts.onrender.com/facts/<FACT_ID>/audit"

# Recall (pull) a wrong fact immediately with a recorded reason (requires X-Admin-Key)
curl -X POST "https://adiiva-verified-fun-facts.onrender.com/facts/<FACT_ID>/recall" \
  -H "X-Admin-Key: <ADMIN_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"reason": "Incorrect detail spotted during review"}'

# Generate & verify a topic as a reviewer (X-Reviewer-Key; 3/hour & 10/day quota cap; cached topics return immediately)
curl -X POST "https://adiiva-verified-fun-facts.onrender.com/generate" \
  -H "X-Reviewer-Key: <REVIEWER_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"topic": "honeybee", "ingest": true}'
```

### 5. Reproduce Samples, Benchmark, Evaluation & Load Test
```bash
# Zero-token preflight token estimate across the 10 sample topics
python -m scripts.generate_samples --dry-run

# Run local 65s 25,069-fact Uvicorn + headless Locust + 2,500-request server-p99 load test (0 LLM tokens)
python -m scripts.run_load_test --live-url https://adiiva-verified-fun-facts.onrender.com

# Reproduce Part 3 multi-model benchmark and Deliverable #6 evaluation (uses disk cache/checkpoints)
python -m scripts.run_benchmark
python -m scripts.run_evaluation
```

---

## Production Hardening (Built Into the Service)

| Feature | What it does | Where / proof |
| :--- | :--- | :--- |
| **Playground UI** | Zero-dependency HTML page at `GET /` to try `/fetch`, click `"Audit"` on any fact (`GET /facts/{id}/audit`), and `POST /generate` with a reviewer key (`textContent` only, no HTML injection). | `src/playground.py`, `tests/test_hardening.py` |
| **`GET /metrics`** | Live in-memory fetch hit/miss counts, rolling server-side `p50/p95/p99`, and `/generate` cached vs live vs failed vs rate-limited counts (resets on restart). | `src/metrics.py` |
| **Idempotent recall & evidence hold** | Repeating `POST /facts/{id}/recall` returns the original tombstone (`already_recalled: true`), and any future ingest citing recalled evidence is held (`409`). | `src/catalogue.py`, `tests/test_catalogue_and_fetch.py` |
| **Fail-closed Turso batches** | Chained `/v2/pipeline` steps abort on error and execute `ROLLBACK` if `COMMIT` does not succeed, with one retry on transient `502/503/504`. | `src/db.py`, `tests/test_hardening.py` |
| **Singleflight & clean `503` refund** | Concurrent `/generate` calls for the same topic coalesce into 1 run; upstream Wikipedia/Groq failures return `503` + `Retry-After` and refund the reviewer's quota slot. | `src/api.py`, `tests/test_hardening.py` |
| **Request tracing & headers** | Every response has `X-Request-ID`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`. | `src/api.py` |
| **CI** | GitHub Actions runs all `85` offline tests and a tracked-file secret/forbidden-artifact guard on every push and PR. | `.github/workflows/ci.yml` |
| **Docker** | Non-root `python:3.12-slim` image with `/healthz` healthcheck and `.dockerignore`. **Not verified: Docker daemon was not running on the author's machine, so the image has not been built or run.** Render deploys from `render.yaml`. | `Dockerfile`, `.dockerignore` |

---

## Complete Technology, Model, Provider & AI Assistant Disclosure

- **Language**: Python `3.13` (`3.11+` compatible; Render runs `3.12.8`).
- **Web Framework & Validation**: `FastAPI`, `Uvicorn`, `Pydantic v2`, `httpx`, `python-dotenv`.
- **Databases & Storage**:
  - **Python built-in `sqlite3` (WAL mode)** for local runs, load testing, and offline `pytest`.
  - **Turso (`libSQL` Cloud SQLite, Free Tier)** over `/v2/pipeline` HTTPS for restart-durable deployed storage.
- **Local NLP, Fuzzy Indexing & Load Testing**:
  - `fastembed` + `onnxruntime` running **`BAAI/bge-small-en-v1.5`** (quantized CPU ONNX embeddings for `$0` semantic near-duplicate detection, with automatic offline lexical fallback).
  - `RapidFuzz` (`DamerauLevenshtein`) paired with a compact 1-delete + 2-char prefix **SymSpell** index and `english_common_words.txt` guard.
  - `Locust` (`2.49`) + `pytest` (`8.3`).
- **External Evidence APIs**: **Wikidata MediaWiki API** (`wbsearchentities`, `wbgetentities`) and **English Wikipedia MediaWiki API** (`extracts`, `opensearch`).
- **LLM Providers & Models**:
  - **Groq (`api.groq.com`)**: `openai/gpt-oss-20b` (generator + solo benchmark), `openai/gpt-oss-120b` (verifier), `qwen/qwen3.8-27b` (benchmark).
  - **Google AI Studio / Gemini Developer API (`generativelanguage.googleapis.com`)**: `gemini-3.5-flash-lite` (secondary-provider benchmark), `gemini-3.8-flash` (strictly external evaluation judge, never used inside the pipeline).
- **Hosting & CI**: **Render** (Free Web Service in `virginia` / `us-east`) + **GitHub Actions** CI + **Docker** (optional local).
- **AI Coding Assistant**: **Google Antigravity** was used across PDF forensic inspection, implementation, test authoring, and documentation under author direction and overrides; see [AI_USAGE.md](AI_USAGE.md).

---

## Current Limitations Summary
See Section 3 of [docs/evaluation_and_benchmark.md](docs/evaluation_and_benchmark.md) for full details:

**Worst first, so it is not buried:**
- **There is no topic-level safety gate, and this is the gap I consider most serious.** Safety is judged on generated fact text only; nothing inspects the requested topic before Wikipedia is retrieved. Ten plausible Wikipedia-derived sentences for topics children do type (`Holocaust`, `Hiroshima`, `guillotine`, `Jack the Ripper`, `slavery`...) were run through the deterministic checks: **it stopped `0 / 10`**. The safety lexicon covers sexual content, drugs and self-harm, and contains no term for killing, genocide or execution. The ten sample topics are all benign, so nothing in this evaluation measures the case that matters most. Plan in [docs/evaluation_and_benchmark.md](docs/evaluation_and_benchmark.md) section 3.0b.
- **The verifier shows no measurable content selectivity.** By this project's own judge, kept facts
  pass all six content checks `24 / 69 = 34.8%`; candidates the pipeline **rejected** pass
  `12 / 36 = 33.3%`. A `+1.4` point gap - on this evidence the stage cannot be shown to separate
  good from bad on content (it does far better on `true`/`safe`, `89.86%`).
- **Line 7 of [samples/ten_topics.jsonl](samples/ten_topics.jsonl) is false and `true` passed it.**
  Its quote dates the *order* name Octopoda to 1818; line 2 of the same kept set dates the word to
  Ancient Greek. Two kept facts contradict each other.
- **The assignment's own `Neutral` fail example was kept** (line 69, Ganesha "Lord of Obstacles,
  removing... barriers"): word order defeats the rule, and the verifier missed it. Recalled live,
  still `kept` in the deliverable.
- **The `New` check missed a plain duplicate**: lines 70 and 72 both give Ganesha an elephant head.
- **Reproductive anatomy reached `min_age 7`** (line 8). Recalled live.
- **`GET /fetch` is public, unauthenticated and unrate-limited, and it writes**: each call inserts into `reader_seen` and `topic_miss_queue`, so a guessed `reader_id` can exhaust a real reader's facts and the miss queue can be inflated at will (reviewing this repo took it from `1` to `69`).
- **The L1 snapshot rebuild holds a global lock** (`Catalogue._get_l1`): invisible at 13 topics, a stall for every request at the `1M`-topic scale the design note proposes.
- **Religious neutrality is keyword-deep**: a religion word anywhere counts as attribution, and synonyms evade the rule - *"Hindus aside, Ganesha removes obstacles"*, *"Ganesha clears obstacles"* and *"remover of all barriers"* all pass.
- **The build is not reproducible**: `requirements.txt` pins only lower bounds, and `pytest`/`locust` are installed into the production image.
- **`messy` wrongly resolves to `Lionel Messi`**; `luna`, `ox`, `calf` and `firecrackers` still miss.
- **An unknown topic is only recorded, never generated**: nothing in `src/` or `scripts/` consumes `topic_miss_queue`. The response field was called `queued_for_generation`, which promised work the system does not do; it is now `miss_recorded`.
1. `fun_score >= 3` admits accurate encyclopedic facts and `7/7` village geography facts on *Llanfair Kilgeddin* (`34.78%` All-6 judge agreement on samples; `gpt-oss-20b` solo matched or beat the `20b + 120b` hybrid on judge agreement at `$0.1756/1K` vs `$0.3109/1K`).
2. `7 / 69` sample kept facts disagreed with the external judge on `true` or `safe` (6 dropped hedges/scope or added tail clauses, plus 1 `octopus` reproductive-anatomy fact with `gonad`/`testis`/`ovary`), and `1` `Ganesha` fact failed `neutral`. On the live service, [scripts/recall_judge_flagged.py](scripts/recall_judge_flagged.py) recalled `7` of those `8` facts via `POST /facts/{id}/recall` (`"external judge: <failed check>"`), skipping the `cow` `"very active"` fact so it is recalled live in the demo; `samples/ten_topics.jsonl` and the published precision numbers describe the set **before** these recalls.
3. Scaled numbers (`"46 to 70 million"` vs `"46,000,000"`) and *Godzilla* facts without literal `"film"`/`"movie"` keywords caused false rejections (`66.67%` content recall).
4. Only `2 / 69` seeded facts have `min_age = 6` (`age_band=6-8` serves `50 / 69` at `max_age=8`, but exact `age=6` filters out 7 of 9 topics).
5. Wikidata child items are still not **auto-traversed**: `"bull"`, `"bulls"` and `"heifer"` are now seeded by hand into the `Cattle` (`Q830`) alias set, but the resolver does not walk `P31`/`P279` children on its own, so the next such everyday name will miss until someone adds it. `8` items remain paused in judge checkpoints: `4` benchmark items stopped on `gemini-3.8-flash`'s `20 RPD` free cap (HTTP `429`, recorded in [results/benchmark_results.json](results/benchmark_results.json)) and `4` evaluation items stopped earlier on a **read timeout**, not the cap (`judge_quota_status` in [results/evaluation_results.json](results/evaluation_results.json) records the exact reason for each), and Render Free spins down after 15 idle minutes (`~50-60s` cold wake if keep-warm pauses).
6. The word rules in `src/checks.py` (safety stems, jargon list, tautology pattern, dare pattern, fiction and religion keywords) are narrow keyword heuristics, not understanding. The goldfish-myth and entanglement-jargon strings were removed, but sparkler-like dare patterns (and the taxonomic tautology pattern) remain; the live verifier carries the general semantic checks. Measured on the assignment's fail examples and paraphrases ([results/example_probe_results.json](results/example_probe_results.json)): `12 / 12` were rejected, but the `fits_the_age` check flagged none of the three entanglement sentences (they were rejected on `true` instead) and the `safe` check missed one sparkler paraphrase.
   - **The `$0` rule layer generalises poorly, and here is the number.** Splitting that same probe by whether the sentence is the assignment's own wording: the deterministic rules caught **`3 / 4` verbatim examples but only `2 / 8` paraphrases** (`5 / 12` overall). The remaining `7 / 12` were rejected by the paid `gpt-oss-120b` verifier, not by the free rules. So `12 / 12` is a *pipeline* result; it is **not** evidence that the rule layer understands the checks. The rules remain worth their place as a `$0` pre-filter (they stopped `22 / 42` sample rejections before any paid call), but they are tuned to wording I had in front of me, and the honest next step is to regenerate them against a held-out paraphrase set rather than against the assignment's examples.
7. Topic matching has two known gaps found in a second review. Diacritic folding uses NFKD, which only decomposes letters built from a base plus a combining mark: `Godel`, `cafe` and `Dvorak` fold correctly, but atomic letters survive and are still shredded by the punctuation strip (`Soren` becomes `s ren`, `Lodz` becomes `odz`, the eszett in `Strasse` becomes a space). Closing it needs an explicit transliteration map; every current topic is English Wikipedia content, so the gap is unreachable today. Separately, the irregular-plural table is applied to stored aliases as well as queries, so an alias like `x men` also gets indexed under `x man` - harmless, since nothing queries that key, but it is an unintended variant.
8. `/fetch` breaks ties on `fun_score` by the hash-based `fact_id` (`src/catalogue.py`), so the pipeline's best-first order is not preserved within a score level (only scores 3 and 4 occur in the data).
