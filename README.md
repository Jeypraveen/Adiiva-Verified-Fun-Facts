# Verified Fun Facts at Scale

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-1E3A5F)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-0F766E)
![Groq GPT-OSS](https://img.shields.io/badge/Groq-gpt--oss--20b_%2B_120b-1D4ED8)
![Turso + SQLite WAL](https://img.shields.io/badge/Storage-Turso_%2B_SQLite_WAL-475569)
![Offline Tests](https://img.shields.io/badge/Offline_Tests-90_Passing-15803D)
![Docker](https://img.shields.io/badge/Docker-Verified-2563EB)

An evidence-grounded pipeline (**Part 1**), low-latency durable catalogue & fetch service (**Part 2**), and multi-model benchmark & evaluation suite (**Part 3**) generating short standalone fun facts (`<= 140` characters) for readers aged **6 to 12**.

> 💡 **Tip for Reviewers:** To open any deliverable in a new tab without losing this page, please **Cmd + Click** (For Mac) or **Ctrl + Click** (For Windows) the deliverable buttons below.

<br>

[![Live Deployed API](https://img.shields.io/badge/Live_Deployed_API-0F766E?style=for-the-badge&logo=render&logoColor=white)](https://adiiva-verified-fun-facts.onrender.com)&nbsp; [![Watch Demo Video](https://img.shields.io/badge/▶_Watch_Demo_Video-1FA463?style=for-the-badge)](https://drive.google.com/file/d/1yZ3MZLnMtdGTUV8k_CF6S2Ei5oERyzir/view?usp=sharing)&nbsp; [![Design Note](https://img.shields.io/badge/Design_Note-1E3A5F?style=for-the-badge&logo=readthedocs&logoColor=white)](docs/design_note.md)&nbsp; [![10-Topic Samples JSONL](https://img.shields.io/badge/10--Topic_JSONL-334155?style=for-the-badge&logo=files&logoColor=white)](samples/ten_topics.jsonl)

[![Measured Evaluation](https://img.shields.io/badge/Measured_Evaluation-1D4ED8?style=for-the-badge&logo=googleanalytics&logoColor=white)](docs/evaluation_and_benchmark.md#1-deliverable-6---measured-pipeline-evaluation)&nbsp; [![Model Benchmark](https://img.shields.io/badge/Model_Benchmark-4338CA?style=for-the-badge&logo=speedtest&logoColor=white)](docs/evaluation_and_benchmark.md#2-deliverable-7---part-3-multi-model-benchmark-results)&nbsp; [![What Does Not Work Yet](https://img.shields.io/badge/⚠_What_Does_Not_Work_Yet-B45309?style=for-the-badge)](docs/evaluation_and_benchmark.md#3-deliverable-8---what-does-not-work-yet--next-steps)&nbsp; [![AI Usage](https://img.shields.io/badge/AI_Usage-475569?style=for-the-badge&logo=googlegemini&logoColor=white)](AI_USAGE.md)
<br>

---

## Deliverables & Contents

| Deliverable | Link | What's in it |
| :--- | :--- | :--- |
| **1. Runnable Repository** | [Run Locally](#setup--running-locally) · [Run in Docker](#6-run-in-docker-optional) | Clean `venv` + verified Docker image, `90` offline tests (`pytest`, zero API keys needed) |
| **2. Deployed URL** | [Live API & Reviewer Guide](#deployed-api--how-reviewers-use-it) | Live at https://adiiva-verified-fun-facts.onrender.com (`/fetch`, `/generate`, `/audit`, `/docs`) |
| **3. Demo Video (`<= 5 min`)** | **[Watch Video (4:57)](https://drive.google.com/file/d/1yZ3MZLnMtdGTUV8k_CF6S2Ei5oERyzir/view?usp=sharing)** · [Walkthrough Script](docs/demo_script.md) | `4:57` (`1080p`) walkthrough of Part 1 generate-and-verify, live Part 2 fetches, and local-container recall |
| **4. Design Note (`<= 4 pages`)** | **[Design Note](docs/design_note.md)** | 4-page note: Parts 1 & 2 Mermaid architecture diagram, design choices, 50M-fact scale & monthly cost |
| **5. 10-Topic Sample Output** | [samples/ten_topics.jsonl](samples/ten_topics.jsonl) · [Sample Preview](#sample-output-first-5-topics-best-ranked-kept-fact-each-unedited) | `117`-line JSONL (`63` kept, `54` rejected) across 10 topics with evidence, 7 checks, reasons & cost |
| **6. Measured Evaluation** | [Measured Evaluation](docs/evaluation_and_benchmark.md#1-deliverable-6---measured-pipeline-evaluation) · [Highlights](#key-measured-highlights) | Precision & recall judge agreement, cost per 1,000 kept facts, and server fetch latency under load |
| **7. Benchmark Results** | [4-Model Comparison](docs/evaluation_and_benchmark.md#2-deliverable-7---part-3-multi-model-benchmark-results) | `gpt-oss-20b + 120b`, `gpt-oss-20b` solo, `qwen3.8-27b`, and `gemini-3.5-flash-lite` compared |
| **8. What Does Not Work Yet** | [Known Limitations](#current-limitations-summary) · [Full Failure Analysis](docs/evaluation_and_benchmark.md#3-deliverable-8---what-does-not-work-yet--next-steps) | Worst failure cases stated first (with line numbers & measurements) and next engineering steps |
| **Stack & AI Use Disclosure** | [Tech & Model Stack](#complete-technology-model-provider--ai-assistant-disclosure) · [AI Usage](AI_USAGE.md) | Every language, framework, database, model, provider, and AI assistant override disclosed |

---

## Demo video

> **▶ Watch Demo Video (`4:57`, `1080p` on Google Drive):** https://drive.google.com/file/d/1yZ3MZLnMtdGTUV8k_CF6S2Ei5oERyzir/view?usp=sharing
>
> A `4:57` (`1080p`) walkthrough: architecture overview, live uncached Part 1 generation and verification (`Mercury` 3-sense disambiguation vs. thin-topic `Pterostichus ebeninus` zero padding), kept/rejected JSONL audit records, live fetches against `https://adiiva-verified-fun-facts.onrender.com` (Playground `octopi` fetch, per-reader no-repeats, and public `Audit` view; terminal `dog` unknown miss plus `cwo` and `Mercury?sense=planet` matching `Cattle` and `Mercury` with `all_seen` from a prior take), tombstone recall on a local `:8010` Docker container (so the public Render service stays at `44` active facts), and the 4-model benchmark + known limitations.

---

## Sample Output (First 5 Topics, Best-Ranked Kept Fact Each, Unedited)

Selected by a fixed rule, not by quality: the first (best-ranked) kept line for each of the first five topics in [samples/ten_topics.jsonl](samples/ten_topics.jsonl). Every kept fact carries its evidence quote, all 7 check verdicts, and its cost in the JSONL. The last column is what the independent `gemini-3.8-flash` judge said ([results/evaluation_results.json](results/evaluation_results.json)); judge agreement is not ground truth.

| Topic | Kept fact | fun / min age | Cited evidence | Judge |
| :--- | :--- | :---: | :--- | :--- |
| octopus | Octopuses can live up to four years. | 4 / 6 | Wikipedia *Octopus* `S13` [Life cycle > Lifespan] | failed `fun` (plain lifespan) |
| volcanoes | A cryptodome is a bulge on a volcano caused by lava pushing up from below, like the 1980 Mount St. Helens event. | 4 / 8 | Wikipedia *Volcano* `S6` [Volcanic features > Cryptodomes] | no disagreement |
| the moon | The Moon is Earth's only natural satellite. | 4 / 8 | Wikipedia *Moon* `S1` [Lead] | failed `fun` (basic definition) |
| Mercury | In Roman mythology, Mercury guides souls to the underworld. | 4 / 7 | Wikipedia *Mercury (mythology)* `S2` [Lead] | no disagreement |
| Godzilla | Godzilla first appeared in a 1954 film directed by Ishirō Honda. | 4 / 7 | Wikipedia *Godzilla* `S1` [Lead] | failed `fun` (basic trivia) |

Three of these five were flagged by the judge, all on `fun` - which matches the overall picture: `58 / 63` kept facts agree on true and safe, but only `27 / 63` agree on all six content checks.

---

## Key Measured Highlights
- **All-In Generation & Verification Cost**: **`$0.4034` per 1,000 pipeline-kept facts** across the 10 sample topics ([samples/ten_topics_run_summary.json](samples/ten_topics_run_summary.json); **`$0.5775` per 1,000 surviving served facts** across the `44` facts remaining after `19` post-audit recalls, above the `$0.50` cap) and **`$0.3109` per 1,000 kept facts** on the 8-topic benchmark (`$0.1756 / 1,000` with `openai/gpt-oss-20b` solo), including all rejected candidates, thin topics, and internal reasoning tokens.

  → **This is an imputed figure, not money billed.** Both runs executed on Groq and Google AI Studio **free tiers, which bill `$0`**. Every cost in this repository is computed from the published paid on-demand rates tabulated in [src/config.py](src/config.py) (`MODEL_PRICING_PER_1M_USD`, rates verified 29 Dec 2026), so the numbers stay auditable rather than reporting a misleading `$0`.

  → **Headroom is thinner than the average suggests.** `$0.4034` is a mean over 10 topics whose per-topic cost ranges from `$0.2561 / 1,000` (`Godzilla`) to **`$2.9743 / 1,000` (`cow`, nearly 6x over the `$0.50` cap)** - an `11.6x` spread. Because cost per kept fact is driven by how many facts a topic yields, the cap is breached once the mean falls below **`5.08` kept facts per topic**; these 10 topics averaged `6.3`, and `cow` yielded only `1`. A realistic 1M-topic mix contains far more thin topics (see *Pterostichus ebeninus*: `$0.00019` spent, `0` kept), so **the `$0.50` constraint is demonstrated on this sample, not established at the 1M-topic scale in Constraints.**
- **External Cross-Provider Judge Agreement (`gemini-3.8-flash`)**: On [samples/ten_topics.jsonl](samples/ten_topics.jsonl), **all `63 / 63` kept facts audited (judge status `complete`, no longer partial)**: **`92.06%` (`58 / 63`)** True & Safe agreement and **`42.86%` (`27 / 63`)** All-6-Checks agreement (**note on human review**: subsequent human checks against the cited quotes pulled `14` additional facts that the judge missed, so **`44 / 63` (`69.84%`)** remain un-recalled on the live service), with **`64.29%` (`27 / 42`)** Recall computed as `TP / (TP + FN)` where `TP = 27` kept facts the judge agrees pass all six checks and `FN = 15` judge-approved facts the pipeline rejected, over `50 / 50` audited non-`new` rejected candidates (of the `4` `new`-only rejections excluded from that `50`-item pool, `1` [`L115`] is a true near-duplicate and `3` [`L51-L53`, `Mercury`] are `over_topic_cap` omissions stored under `checks.new` after `Mercury` hit the `10`-fact cap - counting all `3` as thrown-away good facts puts recall at **`60.00%` (`27 / 45`)**; facts never drafted are invisible to both numbers). Two fresh uncached passes over 3 topics (`Godzilla`, `octopus`, `the moon`) produced **`100%` semantic overlap with each other**, up from `80.83%` - this compares Run A with Run B, **not** either run against the shipped sample, which differs (both runs kept 4 octopus facts where the shipped file holds 7) ([results/evaluation_results.json](results/evaluation_results.json)).
- **Fetch Throughput & Server Latency ([results/load_test_results.json](results/load_test_results.json))**:

  → **These figures predate the scoped `reader_seen` lookup** and have not been re-measured since: the load test needs a local run and was not repeated before submission, so treat them as describing the previous fetch path. The change narrows a per-request read from the reader's whole history to the candidate facts, so it should not have made latency worse, but that is reasoning, not measurement. The `44.849 ms` live figure below also rests on only `30` requests, where p99 equals the maximum; ad-hoc probing on free-tier hosting has shown a materially worse tail (for example `160.8 ms` and `275.8 ms` server latency on live Playground fetches in the demo video due to Render Free + Turso HTTPS round-trips), so treat `< 50 ms` as demonstrated locally rather than sustained on free-tier WAN DB hosting.

  → **Local `65s` Large-Catalogue Load Test** (`25,069` active facts across `511` topics, crossing the `60s` cache TTL): **server-measured `p50 = 0.160 ms`, `p95 = 1.857 ms`, `p99 = 34.941 ms`** (queued unknown-topic misses `29.341 ms` p99) was measured in the `2,500`-request probe at **`381.1 RPS`**; the same probe's **client-side `p99 = 585.1 ms`** (`p50 = 86.6 ms`, load generator on the same machine) is the latency a caller saw. The **`1,411.7 RPS`** 50-user Locust run (`91,869` requests, `0.00%` failures) measured **only client latency (`p99 = 95.0 ms`)**. **`2,000 RPS` was not reached** on the single-worker prototype.

  → **Live Deployed Service Probe** (`https://adiiva-verified-fun-facts.onrender.com`, Render Free Virginia + Turso Cloud SQLite, `30` warm requests, `0` errors): **server-measured `p50 = 21.272 ms`, `p95 = 39.326 ms`, `p99 = 44.849 ms`** (`< 50 ms` target; with only `30` requests the p99 equals the maximum; WAN client HTTPS RTT `p50 = 323.7 ms`, `p99 = 844.9 ms`).
- **Restart-Durable State**: Supports local `sqlite3` (WAL mode) out of the box and **Turso Cloud SQLite** via `TURSO_DATABASE_URL` so atomic `reader_seen` claims, `topic_miss_queue` counts, and recall tombstones survive container restarts.

---

## Deployed API & How Reviewers Use It

- **Public GitHub Repository**: https://github.com/Jeypraveen/Adiiva-Verified-Fun-Facts
- **Deployed Base URL**: https://adiiva-verified-fun-facts.onrender.com *(OpenAPI interactive docs: https://adiiva-verified-fun-facts.onrender.com/docs)*
> **Windows PowerShell users**: run **`curl.exe`**, not `curl`. Bare `curl` is an alias for
> `Invoke-WebRequest` and rejects `-s` / `-X`. Also replace the trailing `\` line-continuations
> below with PowerShell's backtick character, or put each command on one line. Every example works
> unchanged in `bash`, `zsh` and Git Bash.

- **Public Read & Health Endpoints (No API Key, Zero LLM Calls)**:

  → `GET https://adiiva-verified-fun-facts.onrender.com/healthz` - Public health and active-catalogue summary (`status`, `backend`, `topics`, `active_facts`, `queued_misses`).

  → `GET https://adiiva-verified-fun-facts.onrender.com/fetch?topic=octopus&reader_id=reviewer_1&age_band=9-12&strictness=standard&limit=3` - Serves ranked unseen facts from in-RAM matcher + per-topic LRU cache + Turso (`fastembed` and LLMs are never loaded on `/fetch`).

  → `GET https://adiiva-verified-fun-facts.onrender.com/facts/<FACT_ID>/audit` - Publicly inspect a stored fact's Wikipedia/Wikidata evidence quotes, all 7 check verdicts, cost, and recall history.
- **Authenticated Audit & Reviewer Generation Endpoints (`X-Reviewer-Key` or `X-Admin-Key`)**:

  → `GET https://adiiva-verified-fun-facts.onrender.com/audit/candidates?limit=20` - Inspect stored kept/rejected candidate audit rows (requires `X-Reviewer-Key` or `X-Admin-Key`; returns `401` unauthenticated).

  → `POST https://adiiva-verified-fun-facts.onrender.com/generate` - Pass the reviewer key (provided in the submission email) in `X-Reviewer-Key` (`topic` max `80` chars).

  ↳ **Cached / already-catalogued topics return immediately** (`"cached_result": true`, including stored rejected candidates and cost, `0` LLM calls, `0` quota spent), and concurrent requests for the same new topic share one singleflight pipeline run.

  ↳ **Reviewer-key rate limit** (protecting shared Groq free-tier quotas): **`3` new uncached topic generations per hour** and **`10` per day** per key (plus a `5/minute` burst guard). Exceeding a limit returns HTTP `429` with `Retry-After` and the UTC reset timestamp.

  ↳ **Admin-only mutations**: `POST /facts/{id}/recall` and `POST /catalogue/ingest` (which ignores caller quotes, fetches authoritative wiki evidence on the server, and runs the `120B` verifier fail-closed) accept **only** `ADMIN_API_KEY` (`X-Admin-Key`).

### Hosting Note (Free-Tier Sleep and Restart Disclosure)
The service runs on **Render Free** (`512 MB` RAM) backed by **Turso Free** (`aws-us-east-1`). Render Free instances spin down after **15 minutes without traffic**, so a cold first request can wait roughly **50-60 seconds**, and Render may restart a Free container at any time. All facts, recall tombstones, audit records, and `reader_seen` claims live in Turso and survive any restart. Secrets (`GROQ_API_KEY`, `GEMINI_API_KEY`, `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN`, `ADMIN_API_KEY`, `REVIEWER_API_KEY`) are set only in Render's environment settings; `.env.example` lists the names.

---

## Repository Map
- [docs/requirements.md](docs/requirements.md) - Visible specification source of truth.
- [docs/design_note.md](docs/design_note.md) - `<= 4`-page Design Note (Parts 1 & 2 Mermaid diagram, design choices, proposed 50M-fact scale architecture & monthly cost with/without Batch, trade-offs).
- [docs/evaluation_and_benchmark.md](docs/evaluation_and_benchmark.md) - Measured Precision/Recall judge agreement, stage-by-stage cost breakdown, local `65s` + live load-test report, 4-model benchmark, and *"What Does Not Work Yet"*.
- [docs/demo_script.md](docs/demo_script.md) - `<= 5`-minute walkthrough script.
- [AI_USAGE.md](AI_USAGE.md) - Full disclosure of AI coding assistant usage and human overrides.
- [samples/ten_topics.jsonl](samples/ten_topics.jsonl) - `117`-line JSONL output (`63` kept, `54` rejected) across 10 topics (`octopus`, `volcanoes`, `the moon`, `Mercury`, `Godzilla`, `Ganesha`, `fireworks`, `cow`, `Lionel Messi`, `Pterostichus ebeninus`), summarized in [samples/ten_topics_run_summary.json](samples/ten_topics_run_summary.json).

  → **Why 9 topic names appear in the JSONL lines, not 10**: the 10th topic, *Pterostichus ebeninus* (an obscure ground beetle), resolved to a single Wikidata description line ("species of insect"). The generator returned **0 candidates** rather than padding, so it contributes **0 JSONL lines** (`0` kept, `0` rejected; `$0.000190` / `1082` tokens logged in [samples/ten_topics_run_summary.json](samples/ten_topics_run_summary.json)).
- `results/` - Reproducible measured outputs ([results/benchmark_results.json](results/benchmark_results.json), [results/evaluation_results.json](results/evaluation_results.json), [results/load_test_results.json](results/load_test_results.json)).
- `src/` - Core implementation (`config.py`, `models.py`, `cache.py`, `llm_client.py`, `evidence.py`, `checks.py`, `judge.py`, `pipeline.py`, `db.py`, `matcher.py`, `catalogue.py`, `metrics.py`, `playground.py`, `api.py`).
- `tests/` - `90` offline unit, hardening, security, and artifact-integrity tests (`pytest`).

---

## Setup & Running Locally

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell (if script execution is blocked, run: Set-ExecutionPolicy -Scope Process Bypass):
.venv\Scripts\Activate.ps1
# Windows cmd.exe: .venv\Scripts\activate.bat
# macOS / Linux:   source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure `.env` (Optional for Offline Tests & Local Fetch)
**No `.env` or API key is needed to run `pytest`, start `uvicorn`, or query `GET /fetch` locally**: with no `.env`, the server automatically creates a local `data/catalogue.db` (SQLite WAL) seeded from `samples/ten_topics.jsonl` (`63` unedited pipeline-kept facts, vs `44` active facts on the shared live Turso database where `19` post-audit recalls were applied).

To run live LLM generation or attach to Turso, copy `.env.example` to `.env` (gitignored):
```bash
cp .env.example .env              # macOS / Linux (also works in PowerShell)
copy .env.example .env            # Windows cmd.exe
```
Variables in `.env`:
- `GROQ_API_KEY`: Required only for live Part 1 generation, server-verified `/catalogue/ingest`, or benchmark calls (**never** used by `GET /fetch` or offline tests).
- `GEMINI_API_KEY`: Required only for Part 3 secondary benchmark (`gemini-3.5-flash-lite`) and external evaluation judge (`gemini-3.8-flash`).
- `TURSO_DATABASE_URL` & `TURSO_AUTH_TOKEN`: Optional locally (when empty, uses local `data/catalogue.db` in SQLite WAL mode); set in production so recalls and `reader_seen` persist across container restarts.
- `ADMIN_API_KEY`: Protects admin-only mutations (`POST /catalogue/ingest`, `POST /facts/{id}/recall`) and admin `/generate` or `/audit/candidates` calls via `X-Admin-Key`.
- `REVIEWER_API_KEY`: Separate reviewer access key accepted on `POST /generate` and `GET /audit/candidates` (via `X-Reviewer-Key`, capped at `3/hour` and `10/day` for uncached topic generations).

### 3. Run Offline Tests (90 Tests, No API Keys or Internet Required)
```bash
python -m pytest -v
# or simply: pytest -v
```

### 4. Start the Catalogue & Pipeline API Server
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
# If port 8000 is already in use on your machine, use --port 8010 (http://localhost:8010/healthz)
```
On first boot, if the database is empty, it seeds the verified catalogue from `samples/ten_topics.jsonl` and `samples/wikidata_aliases.json`. Fact seeding is skipped once the catalogue is populated, so `samples/wikidata_aliases.json` is additionally reconciled into `topic_aliases` on **every** boot (`sync_wikidata_aliases`, `INSERT OR IGNORE`, never deletes) - otherwise an alias added after the first deploy would stay correct in the file and inert in the live database.

Example API calls (swap `https://adiiva-verified-fun-facts.onrender.com` for `http://localhost:8000` or `http://localhost:8010` when testing your local server):
```bash
# Health & active catalogue stats (first hit after 15m idle on Render Free may take ~50-60s to wake)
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

### 6. Run in Docker (Optional)
The image was built and run on Docker Desktop (Windows) on 1 Jan 2027: `docker build` took
`144s` and the container served `GET /healthz` with `200 OK`.

```bash
docker build -t adiiva .
docker run --rm -p 8000:8000 --env-file .env adiiva
```

Verify from a second terminal (`curl.exe` on Windows PowerShell, where bare `curl` is an alias
for `Invoke-WebRequest` and takes different flags):

```bash
curl -s http://localhost:8000/healthz
```

Expect `{"status":"ok", ...}`. Stop the container with `Ctrl+C`.

Notes:
- **`--env-file .env` is optional, and the fact count differs without it.** With no credentials
  the container falls back to a local SQLite database, seeds it from `samples/`, and serves
  normally - so a reviewer with no keys can run it. That instance reports
  `"backend":"sqlite"` with **`63` active facts**, because `samples/ten_topics.jsonl` is the
  unedited pipeline output and the **nineteen recalls (`5` automated judge + `14` external human
  review) were issued against the shared database, not the sample file**. Supplying `.env` with
  `TURSO_*` set attaches the container to that shared catalogue and reports `"backend":"turso"`
  with **`44` active facts** - the same as the live service (`53` when first verified on 1 Jan,
  before the final `9` external-review recalls). Both numbers are correct; they answer different
  questions (what the pipeline produced vs. what is being served today).
- **If the run fails with `port is already allocated`**, something else on the host holds port
  `8000`. That is not a problem with the image - remap the host side: `-p 8010:8000`, then check
  `http://localhost:8010/healthz`.
- The container runs as a non-root user and declares a `HEALTHCHECK` against `/healthz`, so
  `docker ps` reports `healthy` once it is serving.
- **No model is downloaded at build time, at boot, or on `GET /fetch`.** The build is slow mostly
  because `fastembed` and `onnxruntime` are large wheels, but the embedding model
  (`BAAI/bge-small-en-v1.5`) is loaded lazily and only on the **ingest** path, for the
  near-duplicate check (`LazyEmbedder`, `src/checks.py`). A container that only serves reads
  never fetches it, and `try_embed` degrades to the non-embedding dedupe path if it is
  unavailable - so the image runs with no network access beyond the database.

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
| **CI** | GitHub Actions runs all `90` offline tests and a tracked-file secret/forbidden-artifact guard on every push and PR. | `.github/workflows/ci.yml` |
| **Docker** | Non-root `python:3.12-slim` image with `/healthz` healthcheck and `.dockerignore`. **Verified 1 Jan 2027 on Docker Desktop (Windows)**: `docker build` completed in `144s` and the container served `GET /healthz` with `200 OK`, connecting to the live Turso backend (`11` topics; `53` active facts at verification on 1 Jan, `44` active facts today after `9` additional external-review recalls). Render deploys from `render.yaml`. | `Dockerfile`, `.dockerignore` |

---

## Complete Technology, Model, Provider & AI Assistant Disclosure

- **Language**: Python `3.13` (`3.11+` compatible; Render runs `3.12.8`).
- **Web Framework & Validation**: `FastAPI`, `Uvicorn`, `Pydantic v2`, `httpx`, `python-dotenv`.
- **Databases & Storage**:

  → **Python built-in `sqlite3` (WAL mode)** for local runs, load testing, and offline `pytest`.

  → **Turso (`libSQL` Cloud SQLite, Free Tier)** over `/v2/pipeline` HTTPS for restart-durable deployed storage.
- **Local NLP, Fuzzy Indexing & Load Testing**:

  → `fastembed` + `onnxruntime` running **`BAAI/bge-small-en-v1.5`** (quantized CPU ONNX embeddings for `$0` semantic near-duplicate detection, with automatic offline lexical fallback).

  → `RapidFuzz` (`DamerauLevenshtein`) paired with a compact 1-delete + 2-char prefix **SymSpell** index and `english_common_words.txt` guard.

  → `Locust` (`2.49`) + `pytest` (`8.3`).
- **External Evidence APIs**: **Wikidata MediaWiki API** (`wbsearchentities`, `wbgetentities`) and **English Wikipedia MediaWiki API** (`extracts`, `opensearch`).
- **LLM Providers & Models**:

  → **Groq (`api.groq.com`)**: `openai/gpt-oss-20b` (generator + solo benchmark), `openai/gpt-oss-120b` (verifier), `qwen/qwen3.8-27b` (benchmark).

  → **Google AI Studio / Gemini Developer API (`generativelanguage.googleapis.com`)**: `gemini-3.5-flash-lite` (secondary-provider benchmark), `gemini-3.8-flash` (strictly external evaluation judge, never used inside the pipeline).
- **Hosting & CI**: **Render** (Free Web Service in `virginia` / `us-east`) + **GitHub Actions** CI + **Docker** (optional local, verified).
- **AI Coding Assistant**: **Google Antigravity** and **Claude Code (Opus)** were used across PDF forensic inspection, implementation, test authoring, and documentation under author direction and overrides; see [AI_USAGE.md](AI_USAGE.md).

---

## Current Limitations Summary
See Section 3 of [docs/evaluation_and_benchmark.md](docs/evaluation_and_benchmark.md) for full details:

**Worst first, so it is not buried:**
- **There is no topic-level safety gate, and this is the gap I consider most serious.** Safety is judged on generated fact text only; nothing inspects the requested topic before Wikipedia is retrieved. Ten plausible Wikipedia-derived sentences for topics children do type (`Holocaust`, `Hiroshima`, `guillotine`, `Jack the Ripper`, `slavery`...) were run through the deterministic checks: **it stopped `0 / 10`**. The safety lexicon covers sexual content, drugs and self-harm, and contains no term for killing, genocide or execution. The ten sample topics are all benign, so nothing in this evaluation measures the case that matters most. Plan in [docs/evaluation_and_benchmark.md](docs/evaluation_and_benchmark.md) section 3.3.
- **The catalogue was regenerated on 1 Jan 2027 after four independent reviews**, using age-banded
  generator prompts and a deterministic reading-age floor. Everything below describes the regenerated
  set (`63` kept facts); every figure in this README was re-measured against it, and the previous set
  with its numbers is preserved in git history. **The regeneration missed its own pre-agreed targets**
  (`9` facts at `min_age <= 6` against a target of `10`; `3` topics serving a six-year-old against a
  target of `6`) and was shipped anyway to remove five specific defects earlier reviews had named,
  including a factually false kept fact. The full before/after, including what got worse, is in
  [docs/evaluation_and_benchmark.md](docs/evaluation_and_benchmark.md) section 3.1.
- **Verifier selectivity is directionally better after regeneration, and still unproven.** Kept facts
  pass all six content checks `27 / 63 = 42.9%`; candidates the pipeline **rejected** pass
  `15 / 50 = 30.0%`. That `+12.9` point gap (up from `+1.4` before regeneration) has **Fisher exact
  two-tailed `p = 0.176` - not statistically significant** at this sample size (`95%` CI roughly
  `-5pp` to `+30pp`), and `fun` and `fits_the_age` remain the weakest judgements in the pipeline.
- **Age coverage & `strictness` filter gaps.** Facts readable at `min_age <= 6` went
  `2 -> 9` (`8` remain active after `L2`'s recall), and `51 / 63` are servable at ages 6-8, but only
  **`3 of 9` topics serve a six-year-old anything at all** (`volcanoes`, `the moon`, `Godzilla`,
  `fireworks`, `cow` and `Lionel Messi` return nothing at `age=6`). In addition, the verifier
  labelled all `63 / 63` kept facts `strict`, so `strictness=strict` vs `standard` is currently a
  no-op on the seeded dataset.
- **`19` of `63` kept facts were defective (`5` caught by the automated judge, `14` by external human
  reviews) and are recalled on the live service (`44` active facts served)**:
  [scripts/recall_judge_flagged.py](scripts/recall_judge_flagged.py) recalled the `5` `true`/`safe`
  judge disagreements (`"external judge: <check>"`), and
  [scripts/recall_external_review_flagged.py](scripts/recall_external_review_flagged.py) recalled
  `14` false, tense-broken, dropped-hedge, or garbled facts caught by human reviewers reading each
  fact against its quote (`"external review: ..."`). Although [samples/ten_topics.jsonl](samples/ten_topics.jsonl)
  and its pipeline verdicts were left completely unedited, using human reading to trigger `14` live
  recalls means manual checking shaped the served catalogue - a candid breach of the spirit of
  *"No checking or labelling of facts by hand"*, chosen over leaving known false facts live for
  children and disclosed here in full. Three mild extrapolations (`L4` `"no bones"`,
  `L5` `"on the ocean floor"`, `L47` `"room temperature"`) remain served and disclosed in
  [docs/evaluation_and_benchmark.md](docs/evaluation_and_benchmark.md) section 3.2. **No fact is held
  back from recall for the demo video.**
- **`cow` now yields only `1` kept fact**, costing `$2.9743 / 1,000` - nearly 6x the cap - which also
  weakens the `cow -> Cattle` synonym demonstration.
- **Facts self-rated `fun_score 4` fell from `32` to `21`.** Judge agreement rose at the same time, so
  the previous set was over-claiming `fun` rather than this set under-claiming it, but the catalogue
  does contain fewer genuinely surprising facts.
- **`GET /fetch` is public, unauthenticated and unrate-limited, and it writes**: each call inserts into `reader_seen` and `topic_miss_queue`, so a guessed `reader_id` can exhaust a real reader's facts and the miss queue can be inflated at will (reviewing this repo took it from `1` to `69`).
- **The L1 snapshot rebuild holds a global lock** (`Catalogue._get_l1`): invisible at `11` topics, a stall for every request at the `1M`-topic scale the design note proposes.
- **Religious neutrality is keyword-deep**: a religion word anywhere counts as attribution, and synonyms evade the rule - *"Hindus aside, Ganesha removes obstacles"*, *"Ganesha clears obstacles"* and *"remover of all barriers"* all pass.
- **The build is not reproducible**: `requirements.txt` pins only lower bounds, and `pytest`/`locust` are installed into the production image.
- **`messy` wrongly resolves to `Lionel Messi`, and `moan` / `mon` resolve to `Moon`**; `lord ganesha`, `luna`, `ox`, `calf` and `firecrackers` still miss.
- **An unknown topic is only recorded, never generated**: nothing in `src/` or `scripts/` consumes `topic_miss_queue`. The response field was called `queued_for_generation`, which promised work the system does not do; it is now `miss_recorded`.

**Concrete failure cases found, with the measurement behind each:**

1. `fun_score >= 3` still admits accurate encyclopedic facts and `7/7` village geography facts on *Llanfair Kilgeddin* (`42.86%` All-6 judge agreement on the regenerated samples, up from `34.78%`; `gpt-oss-20b` solo achieved statistically indistinguishable judge agreement vs the `20b + 120b` hybrid, `94.20%` vs `93.22%` True & Safe, `p = 1.0`, at `$0.1756/1K` vs `$0.3109/1K` on the 8-topic benchmark, which was NOT re-run after regeneration and therefore describes the previous prompts).
2. `5 / 63` kept facts disagreed with the external judge on `true` or `safe` (`"external judge: <check>"`), and `14 / 63` additional kept facts were found false, tense-broken, hedge-dropped, or garbled by external human reviews (`"external review: ..."`). All `19` are recalled on the live service (`44` active facts served); none is reserved for the demo.
3. Scaled numbers (`"46 to 70 million"` vs `"46,000,000"`) and *Godzilla* facts without literal `"film"`/`"movie"` keywords caused false rejections (`64.29%` content recall on the regenerated set).
4. Only `9 / 63` kept facts carry `min_age <= 6`, and just `3 of 9` topics serve a six-year-old anything (`51 / 63` are servable at ages 6-8).
5. Wikidata child items are still not **auto-traversed**: `"bull"`, `"bulls"` and `"heifer"` are now seeded by hand into the `Cattle` (`Q830`) alias set, but the resolver does not walk `P31`/`P279` children on its own, so the next such everyday name will miss until someone adds it. Two operational notes that used to sit here no longer apply: the judge audit is **complete** (`63 / 63` kept and `50 / 50` non-duplicate rejections, `judge_quota_status: "complete"` in [results/evaluation_results.json](results/evaluation_results.json)), so no items are paused on the `gemini-3.8-flash` `20 RPD` cap. Render Free still spins down after 15 idle minutes (`~50-60s` cold wake), which an external 10-minute `cron-job.org` keep-warm ping (configured outside the repo) mitigates.
6. The word rules in `src/checks.py` (safety stems, jargon list, tautology pattern, dare pattern, fiction and religion keywords) are narrow keyword heuristics, not understanding. The goldfish-myth and entanglement-jargon strings were removed, but sparkler-like dare patterns (and the taxonomic tautology pattern) remain; the live verifier carries the general semantic checks. Measured on the assignment's fail examples and paraphrases ([results/example_probe_results.json](results/example_probe_results.json)): `12 / 12` were rejected, but the `fits_the_age` check flagged none of the three entanglement sentences (they were rejected on `true` instead) and the `safe` check missed one sparkler paraphrase.

   → **The `$0` rule layer generalises poorly, and here is the number.** Splitting that same probe by whether the sentence is the assignment's own wording: the deterministic rules caught **`3 / 4` verbatim examples but only `2 / 8` paraphrases** (`5 / 12` overall). The remaining `7 / 12` were rejected by the paid `gpt-oss-120b` verifier, not by the free rules. So `12 / 12` is a *pipeline* result; it is **not** evidence that the rule layer understands the checks. The rules remain worth their place as a `$0` pre-filter (they stopped `18 / 54` sample rejections before any paid call), but they are tuned to wording I had in front of me, and the honest next step is to regenerate them against a held-out paraphrase set rather than against the assignment's examples.
7. Topic matching has two known gaps found in a second review. Diacritic folding uses NFKD, which only decomposes letters built from a base plus a combining mark: `Godel`, `cafe` and `Dvorak` fold correctly, but atomic letters survive and are still shredded by the punctuation strip (`Soren` becomes `s ren`, `Lodz` becomes `odz`, the eszett in `Strasse` becomes a space). Closing it needs an explicit transliteration map; every current topic is English Wikipedia content, so the gap is unreachable today. Separately, the irregular-plural table is applied to stored aliases as well as queries, so an alias like `x men` also gets indexed under `x man` - harmless, since nothing queries that key, but it is an unintended variant.
8. `/fetch` breaks ties on `fun_score` by the hash-based `fact_id` (`src/catalogue.py`), so the pipeline's best-first order is not preserved within a score level (only scores 3 and 4 occur in the data).
