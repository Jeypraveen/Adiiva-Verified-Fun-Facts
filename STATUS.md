# Project Handoff Status - Verified Fun Facts at Scale

**Snapshot Date**: `2026-12-31` (IST) | **Target Deadline**: Saturday `2027-01-02` EOD (by email)
**Public GitHub Repository**: https://github.com/Jeypraveen/Adiiva-Verified-Fun-Facts (`main` branch)
**Live Deployed URL**: https://adiiva-verified-fun-facts.onrender.com (Render Free `virginia` + Turso Cloud SQLite `aws-us-east-1`; `7` judge-flagged `true`/`safe`/`neutral` sample facts recalled via `POST /facts/{id}/recall`, `fact_64908934fe01c8a6` left active for live demo recall)
**Current Stage**: Code, samples, live deployment, `>60s` 25,069-fact load test + live Render latency probe, external `gemini-3.8-flash` judge runs, automated live API recalls, and documentation sync **complete** (`82/82` offline `pytest` passing; Docker image **UNVERIFIED** because Docker daemon was not run). Demo video recording (`<= 5` minutes) and final submission email **remaining**.

---

## 1. Project Summary, Stack, Models, Providers & AI Usage

- **Language**: Python `3.13` locally (`3.12.8` pinned on Render).
- **API & Validation**: `FastAPI`, `Uvicorn`, `Pydantic v2`, `httpx`, `python-dotenv`.
- **Databases**: Local `sqlite3` (WAL mode) and **Turso Cloud SQLite (`libSQL` Free Tier)** over conditional `/v2/pipeline` HTTP/2 batches (`ROLLBACK` on failed `COMMIT`).
- **Local NLP & Fuzzy Search**: `fastembed` + `onnxruntime` (`BAAI/bge-small-en-v1.5` quantized ONNX embeddings with offline lexical fallback; never loaded on `/fetch`) and `RapidFuzz` (`DamerauLevenshtein`) with a 1-delete + 2-char prefix SymSpell index and `english_common_words.txt` guard.
- **Testing & Load Testing**: `pytest` (`82` tests) and `Locust` (`2.49`).
- **External Evidence APIs**: **Wikidata MediaWiki API** (`wbsearchentities`, `wbgetentities`) and **English Wikipedia MediaWiki API** (`extracts`, `opensearch`, full plain-text multi-section sampling).
- **LLM Providers & Models**:
  - **Groq (`api.groq.com`)**: `openai/gpt-oss-20b` (generator + solo benchmark), `openai/gpt-oss-120b` (chunked `<= 7` verifier), `qwen/qwen3.8-27b` (benchmark).
  - **Google AI Studio (`generativelanguage.googleapis.com`)**: `gemini-3.5-flash-lite` (benchmark), `gemini-3.8-flash` (isolated external judge only).
- **AI Coding Assistant**: **Google Antigravity** (see [AI_USAGE.md](AI_USAGE.md)).

---

## 2. Verified Deliverables & Current Metrics (From Committed JSON Artifacts)

1. **Offline Test Suite**: `python -m pytest -q` -> **`82 passed`**.
2. **10-Topic Sample Output ([samples/ten_topics.jsonl](samples/ten_topics.jsonl), [samples/ten_topics_run_summary.json](samples/ten_topics_run_summary.json))**:
   - `111` JSONL lines (`69` kept, `42` rejected across 9 emitting topics + `0` candidates / `891` tokens / `$0.000158` on thin stub *Pterostichus ebeninus*).
   - `71,393` total tokens (`57,012` prompt, `14,381` completion, `8,157` reasoning), `$0.023498` total -> **`$0.3406` per 1,000 kept facts** (`<= $0.50`).
3. **External Judge Evaluation ([results/evaluation_results.json](results/evaluation_results.json))**:
   - Kept facts (`69 / 69` audited; precision describes the `69`-fact sample set **before** the `7` post-audit live API recalls): **`89.86%` (`62 / 69`)** True & Safe judge agreement; **`34.78%` (`24 / 69`)** All-6-Checks judge agreement.
   - Non-duplicate content rejections (`36 / 40` audited, `4` remaining in `.cache/judge_eval_checkpoint.json`): **`66.67%` (`TP / (TP + FN) = 24 / (24 + 12)`, TP = kept facts the judge fully agrees with, FN = judge-approved facts the pipeline rejected; never-drafted facts are not counted)** Recall.
   - Live uncached `Run A` vs `Run B` comparability (`Godzilla`, `octopus`, `the moon`, `43,686` tokens, `$0.2727 / 1,000` kept, `0` `verifier_incomplete` rejections): **`80.83%`** directional (`A -> B`), **`82.83%`** symmetric.
4. **4-Config Benchmark ([results/benchmark_results.json](results/benchmark_results.json), 8 topics)**:
   - `groq_hybrid_20b_120b`: `63/97` kept (`7/7` on *Llanfair Kilgeddin*), **`$0.3109/1K`**, `1,009.2 ms`/call; True+Safe **`93.22%` (`55/59`, `4` unjudged)**, All-6 **`42.37%` (`25/59`)**.
   - `groq_20b_only`: `69/97` kept (`7/7` on *Llanfair Kilgeddin*), **`$0.1756/1K`**, `948.8 ms`/call; True+Safe **`94.20%` (`65/69`)**, All-6 **`43.48%` (`30/69`)** (matched or beat the hybrid at lower cost).
   - `qwen3_8_27b_only`: `51/97` kept (`1/8` on *Llanfair Kilgeddin*), **`$1.6159/1K`** (`> $0.50`), `1,163.5 ms`/call; True+Safe **`96.08%` (`49/51`)**, All-6 **`56.86%` (`29/51`)**.
   - `gemini_3_5_flash_lite_only`: `35/51` kept (`1/2` on *Llanfair Kilgeddin*), **`$0.6957/1K`** (`> $0.50`), `1,105.6 ms`/call; True+Safe **`88.57%` (`31/35`)**, All-6 **`40.00%` (`14/35`)**.
5. **Load Test & Live Latency ([results/load_test_results.json](results/load_test_results.json))**:
   - Local `65s` / `25,069`-fact tests: server **`p50 = 0.160 ms`, `p95 = 1.857 ms`, `p99 = 34.941 ms`** (`< 50 ms`) was measured in the `2,500`-request async probe at **`381.1 RPS`**; the same probe's client-side `p99` was **`585.144 ms`** (`p50 = 86.647 ms`). The `50`-user Locust run at **`1,411.7 RPS`** (`91,869` requests, `0` failures) measured **only client latency (`client p99 = 95.0 ms`)**. **`2,000 RPS` was not reached**.
   - Live Render + Turso `30`-request probe (`https://adiiva-verified-fun-facts.onrender.com`): server **`p50 = 21.272 ms`, `p95 = 39.326 ms`, `p99 = 44.849 ms`** (`< 50 ms`; WAN client RTT `p50 = 323.687 ms`).
6. **Design Note ([docs/design_note.md](docs/design_note.md))**: Rendered at `2.54 cm` margins and `11 pt` font -> **`<= 4` pages** on both US Letter and A4, with unbuilt 50M-scale components explicitly labelled `proposed, not built` and monthly LLM cost computed at `$0.3109 / 1,000` (`$1,541/mo` sync, `$1,074/mo` with Groq Batch).

---

## 3. Remaining Steps Before Saturday 2 January EOD
1. **(Optional, after daily Gemini reset)** Run `python -m scripts.run_evaluation` and `python -m scripts.run_benchmark` (`2` API calls total) if you wish to complete the final `8` checkpointed judge items.
2. **Record `<= 5`-minute demo video** following [docs/demo_script.md](docs/demo_script.md) (`4:35` target) against `https://adiiva-verified-fun-facts.onrender.com`.
3. **Configure `cron-job.org` 10-minute `GET /healthz` ping** and send submission email (repo URL, live Render URL, `REVIEWER_API_KEY`, video link, and `docs/design_note.md` / PDF).
