# Project Handoff Status - Verified Fun Facts at Scale

**Snapshot Date**: `2027-01-02` (IST) | **Target Deadline**: Saturday `2027-01-02` EOD (by email)
**Public GitHub Repository**: https://github.com/Jeypraveen/Adiiva-Verified-Fun-Facts (`main` branch)
**Live Deployed URL**: https://adiiva-verified-fun-facts.onrender.com (Render Free `virginia` + Turso Cloud SQLite `aws-us-east-1`; `44` active facts served out of `63` generated after `19` API recalls: `5` automated judge + `14` external human review; no fact is reserved for the demo)
**Demo Video (`4:57`, `1080p`)**: https://drive.google.com/file/d/1yZ3MZLnMtdGTUV8k_CF6S2Ei5oERyzir/view?usp=sharing
**Current Stage**: **All deliverables complete and verified** (`90/90` offline `pytest` passing, live Render + Turso serving `44` active facts, `<= 4`-page Design Note verified, Docker verified, and `4:57` demo video published).

---

## 1. Project Summary, Stack, Models, Providers & AI Usage

- **Language**: Python `3.13` locally (`3.12.8` pinned on Render).
- **API & Validation**: `FastAPI`, `Uvicorn`, `Pydantic v2`, `httpx`, `python-dotenv`.
- **Databases**: Local `sqlite3` (WAL mode) and **Turso Cloud SQLite (`libSQL` Free Tier)** over conditional `/v2/pipeline` HTTP/2 batches (`ROLLBACK` on failed `COMMIT`).
- **Local NLP & Fuzzy Search**: `fastembed` + `onnxruntime` (`BAAI/bge-small-en-v1.5` quantized ONNX embeddings with offline lexical fallback; never loaded on `/fetch`) and `RapidFuzz` (`DamerauLevenshtein`) with a 1-delete + 2-char prefix SymSpell index, irregular-plural table, NFKD diacritic folding, and `english_common_words.txt` guard.
- **Testing & Load Testing**: `pytest` (`90` tests) and `Locust` (`2.49`).
- **External Evidence APIs**: **Wikidata MediaWiki API** (`wbsearchentities`, `wbgetentities`) and **English Wikipedia MediaWiki API** (`extracts`, `opensearch`, full plain-text multi-section sampling).
- **LLM Providers & Models**:

  → **Groq (`api.groq.com`)**: `openai/gpt-oss-20b` (generator + solo benchmark), `openai/gpt-oss-120b` (chunked `<= 7` verifier), `qwen/qwen3.8-27b` (benchmark).

  → **Google AI Studio (`generativelanguage.googleapis.com`)**: `gemini-3.5-flash-lite` (benchmark), `gemini-3.8-flash` (isolated external judge only).
- **AI Coding Assistants**: **Google Antigravity** and **Claude Code (Opus)** (see [AI_USAGE.md](AI_USAGE.md)).

---

## 2. Verified Deliverables & Current Metrics (From Committed JSON Artifacts)

1. **Offline Test Suite**: `python -m pytest -q` -> **`90 passed`**.
2. **10-Topic Sample Output ([samples/ten_topics.jsonl](samples/ten_topics.jsonl), [samples/ten_topics_run_summary.json](samples/ten_topics_run_summary.json))**:

   → `117` JSONL lines (`63` kept, `54` rejected across 9 emitting topics + `0` candidates / `1,082` total tokens [`1,048` prompt + `34` completion] / `$0.00019` on thin stub *Pterostichus ebeninus*).

   → `76,458` total tokens (`60,752` prompt, `15,706` completion, `9,251` reasoning), `$0.025412` total imputed spend -> **`$0.4034` per 1,000 kept facts** (`<= $0.50` on this sample; range `$0.2561/1K` on `Godzilla` to `$2.9743/1K` on `cow`).
3. **External Judge Evaluation ([results/evaluation_results.json](results/evaluation_results.json))**:

   → Kept facts (`63 / 63` audited, judge status `complete`, `56,930` judge tokens; describes the `63`-fact output **before** the `19` post-audit live API recalls that leave `44` active facts served): **`92.06%` (`58 / 63`)** True & Safe and **`42.86%` (`27 / 63`)** All-6 agreement.

   → Audited rejections (`50 / 50` audited, `4` `new`-only items excluded [`1` duplicate `L115` + `3` `over_topic_cap` `L51-L53`]): **`64.29%` Recall** (`TP / (TP + FN) = 27 / (27 + 15)`, or `60.00% = 27 / 45` if all `3` unjudged `over_topic_cap` items count as `FN`). Selectivity gap `+12.9pp` (`27/63` vs `15/50`) has Fisher exact `p = 0.176` (not statistically significant).

   → Live uncached `Run A` vs `Run B` comparability (`16` Groq calls, `42,560` tokens, `5,115` reasoning tokens, `33` kept across 6 runs, `$0.4318 / 1,000` kept): **`100.00%` semantic overlap** (`90.48%` vs shipped sample; `0` `verifier_incomplete` rejections).
4. **4-Config Benchmark ([results/benchmark_results.json](results/benchmark_results.json), 8 topics, pre-regeneration prompts)**:

   → `groq_hybrid_20b_120b`: `63/97` kept (`7/7` on *Llanfair Kilgeddin*), **`$0.3109/1K`**, `1,009.2 ms`/call; True+Safe **`93.22%` (`55/59`, `4` unjudged)**, All-6 **`42.37%` (`25/59`)**.

   → `groq_20b_only`: `69/97` kept (`7/7` on *Llanfair Kilgeddin*), **`$0.1756/1K`**, `948.8 ms`/call; True+Safe **`94.20%` (`65/69`)**, All-6 **`43.48%` (`30/69`)** (`p = 1.0` vs hybrid, `43.5%` cheaper).

   → `qwen3_8_27b_only`: `51/97` kept (`1/8` on *Llanfair Kilgeddin*), **`$1.6159/1K`** (`> $0.50`), `1,163.5 ms`/call; True+Safe **`96.08%` (`49/51`)**, All-6 **`56.86%` (`29/51`)**.

   → `gemini_3_5_flash_lite_only`: `35/51` kept (`1/2` on *Llanfair Kilgeddin*), **`$0.6957/1K`** (`> $0.50`), `1,105.6 ms`/call; True+Safe **`88.57%` (`31/35`)**, All-6 **`40.00%` (`14/35`)**.
5. **Load Test & Live Latency ([results/load_test_results.json](results/load_test_results.json), measured prior to scoped `reader_seen` lookup)**:

   → Local `65s` / `25,069`-fact tests: server **`p50 = 0.160 ms`, `p95 = 1.857 ms`, `p99 = 34.941 ms`** (`< 50 ms`) in the `2,500`-request probe at **`381.1 RPS`** (client-side `p99 = 585.144 ms`, `p50 = 86.647 ms`). The `50`-user Locust run at **`1,411.7 RPS`** (`91,869` requests, `0` failures) measured **only client latency (`client p99 = 95.0 ms`)**. **`2,000 RPS` was not reached**.

   → Live Render + Turso `30`-request probe: server **`p50 = 21.272 ms`, `p95 = 39.326 ms`, `p99 = 44.849 ms`** (`p99 == max` at `n=30`; WAN client RTT `p50 = 323.687 ms`).
6. **Design Note ([docs/design_note.md](docs/design_note.md))**: Rendered with live Mermaid SVG at `2.54 cm` margins and `11 pt` font -> **`4 pages` on both US Letter and A4**, labeling unbuilt 50M-scale components `proposed, not built` and computing monthly LLM cost at the current `$0.4034 / 1,000` sample rate (`$1,818/mo` sync, `$1,213/mo` with Groq Batch; `~$20.2K` 500-day backfill).

---

## 3. Final Submission Checklist (`2027-01-02`)
1. **Demo video (`<= 5` minutes)**: **Complete (`4:57`, `1920x1080`)** - https://drive.google.com/file/d/1yZ3MZLnMtdGTUV8k_CF6S2Ei5oERyzir/view?usp=sharing (linked in `README.md`, walkthrough in [docs/demo_script.md](docs/demo_script.md)).
2. **Submission package**: Public GitHub repo URL, live Render URL, `REVIEWER_API_KEY` (provided privately in submission email), Google Drive demo video URL, and [docs/design_note.md](docs/design_note.md).
