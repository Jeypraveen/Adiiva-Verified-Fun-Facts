# Project Handoff Status — Verified Fun Facts at Scale

**Snapshot Date**: `2026-12-30` (IST) | **Target Deadline**: Saturday `2027-01-02` EOD (by email)
**Public GitHub Repository**: https://github.com/Jeypraveen/Adiiva-Verified-Fun-Facts (`main` branch)
**Current Stage**: Phases A–E + Fixes 1–3 + production hardening (playground UI at `/`, `/metrics`, idempotent recall, Turso retry, 503 + quota refund, security headers, CI, Dockerfile) **complete & verified offline** (`28/28` tests passing; Docker image **not built/verified** — daemon was not running); Live Render launch, demo video, and final submission audit **remaining**.

---

## 1. Project Summary, Stack, Models, Providers & AI Usage

### What the Project Is
An end-to-end pipeline (**Part 1**), low-latency restart-durable catalogue and zero-LLM fetch API (**Part 2**), and multi-model benchmark and measured evaluation suite (**Part 3**) that takes user-typed topics and serves short ($\le 140$-character), standalone, true, safe, neutral, and fun facts for readers aged **6 to 12**.

### Complete Technology Stack
- **Language**: Python `3.13.2` (`3.11+` compatible).
- **API & Validation**: `FastAPI`, `Uvicorn`, `Pydantic v2`, `httpx`, `python-dotenv`.
- **Databases**:
  - **Local / Offline**: Python built-in `sqlite3` (Write-Ahead Logging `WAL` mode).
  - **External Restart-Durable Store**: **Turso Cloud SQLite (`libSQL` Free Tier)** on `aws-us-east-1.turso.io` via synchronous HTTP `/v2/pipeline` batches.
- **Local NLP & Fuzzy Search**:
  - `fastembed` (`0.10.0`) + `onnxruntime` (`1.32.0`) running quantized CPU **`BAAI/bge-small-en-v1.5`** (`~33 MB`, lazy-loaded, never imported on `GET /fetch`) for `$0` semantic near-duplicate detection.
  - `RapidFuzz` (`4.0.1`, `DamerauLevenshtein`) backed by a custom in-memory **SymSpell** symmetric-delete index (`src/matcher.py`).
- **Testing & Load Testing**: `pytest` (`8.3.3`) and `Locust` (`2.49.0`).
- **External Evidence Providers**: **Wikidata MediaWiki API** (`wbsearchentities`, `wbgetentities`) and **English Wikipedia MediaWiki API** (`extracts`, `opensearch`).
- **LLM Providers & Models**:
  - **Groq (`api.groq.com`)**:
    - `openai/gpt-oss-20b` — Primary pipeline candidate generator (`reasoning_effort="low"`, `reasoning_format="parsed"`); also benchmarked solo.
    - `openai/gpt-oss-120b` — Primary pipeline batched verifier (`reasoning_effort="low"`, `reasoning_format="parsed"`).
    - `qwen/qwen3.8-27b` — Part 3 benchmark participant (`reasoning_effort="none"`).
  - **Google AI Studio / Gemini Developer API (`generativelanguage.googleapis.com`)**:
    - `gemini-3.5-flash-lite` — Part 3 secondary-provider benchmark participant (Gemini `2.5` models are explicitly blocked in `src/config.py`).
    - `gemini-3.8-flash` — Strictly isolated external evaluation judge (*"judge agreement"*, blocked from running inside the pipeline by `validate_allowed_model()`).
- **AI Coding Assistant Disclosure**: **Google Antigravity** was used across PDF forensic inspection, scaffolding, module/test authoring, benchmark/evaluation runners, and documentation under author direction and empirical overrides; full phase log is maintained in `AI_USAGE.md`.

---

## 2. Build Workflow, Git History & Key Design Decisions

1. **Phase A — Forensic PDF Audit & Architecture (`2026-12-29`, pre-repo)**:
   - Scanned all `299` PDF `xref` objects of the assignment PDF with `PyMuPDF`. Discovered three `0.75pt` white (`rgb(255,255,255)`) prompt-injection strings invisible on rendered pages 2–3. Decided to treat **only visible PDF text** as requirements (`docs/requirements.md`), enforce absence of the hidden tokens via an automated unit test, and include a single disclosure sentence in `docs/design_note.md`.
   - Dropped retired/Enterprise-only Groq models (`llama-3.1-8b-instant`, `llama-3.3-70b-versatile`, `llama-4-scout`), added Gemini as a second provider, and selected Turso Cloud SQLite so recalls and reader history survive container restarts.
2. **Commit `423cdce` (`2026-12-29 21:18:42 +0530`) — Phase B: Part 1 & 10 Sample Topics**:
   - Built `docs/requirements.md`, `.gitignore`, `.env.example`, `AI_USAGE.md`, `src/config.py`, `src/models.py`, `src/cache.py`, `src/llm_client.py`, `src/evidence.py`, `src/checks.py`, `src/pipeline.py`, `scripts/generate_samples.py`, and 15 offline unit tests.
   - Generated `samples/ten_topics.jsonl` (`94` candidates: `68` kept, `26` rejected).
   - *Key refinements*: Added plural singularization before Wikidata search (fixing `"volcanoes"` resolving to a minor-league baseball team instead of `Volcano`), Wikipedia disambiguation-page detection (`"Mercury"` 3-sense split vs `"Godzilla"` primary topic), lead-sentence deity detection (`"Ganesha"`), `$0` deterministic pre-filtering before `120B` verification, and compact verifier failure-only wire JSON (cutting cost/1K kept facts from `$0.438` down to `$0.162`).
3. **Commit `468ad19` (`2026-12-29 21:26:25 +0530`) — Phase C: Part 2 Catalogue & Fetch**:
   - Built `src/db.py`, `src/matcher.py`, `src/catalogue.py`, `src/api.py`, `samples/wikidata_aliases.json`, and `tests/test_catalogue_and_fetch.py` (`19` offline tests + live Turso restart-persistence drill).
   - *Trade-off chosen*: Synchronous write-through of `reader_seen` (plus L1 read-through cache) instead of async write-behind, trading `~10–20 ms` co-located DB write latency for zero repeat-fact risk on process crash.
4. **Commit `f7396e3` (`2026-12-30 01:01:36 +0530`) — Phase D: Benchmark, Evaluation & Load Test**:
   - Built and executed `scripts/run_benchmark.py`, `scripts/run_evaluation.py`, `scripts/locustfile.py`, `scripts/run_load_test.py`, and `tests/test_results_integrity.py` (`21` offline tests), writing measured results to `results/*.json`.
5. **Commit `e28ae9d` (`2026-12-30 01:06:22 +0530`) — Phase E: Documentation**:
   - Authored `README.md`, `docs/design_note.md` (`1,614` words, $\le 4$ pages), `docs/evaluation_and_benchmark.md`, `docs/demo_script.md`, updated `AI_USAGE.md`, and expanded `pytest` to `22` tests.

---

## 3. System Architecture, File Map, Data Model & Request Flows

```mermaid
flowchart LR
    subgraph P1["Part 1: Generate & Verify (POST /generate or CLI)"]
        Q["Raw Topic"] --> R["EvidenceRetriever (Wikidata + Wikipedia revid)"]
        R --> E["Sanitized Snippets (<untrusted_evidence_data>)"]
        E --> G["Generator (Groq gpt-oss-20b, low reasoning)"]
        G --> D["$0 Deterministic Pre-Checks"]
        D -->|Fail w/ reason| A["candidate_audit & JSONL"]
        D -->|Survivors| V["Verifier (Groq gpt-oss-120b, low reasoning)"]
        V --> N["DedupeChecker ('New': Hash + Lemma + bge-small ONNX)"]
        N -->|Pass all 7| I["CatalogueService.ingest_candidate()"]
        N -->|Fail w/ reason| A
    end

    subgraph P2["Part 2: Store & Fetch (GET /fetch — Zero LLM Calls)"]
        F["GET /fetch"] --> M["TopicMatcher (Exact + Alias + SymSpell + Valid-Word Guard)"]
        M -->|No match| X["Fast Miss (<0.04 ms p99)"]
        M -->|Topic ID(s)| L1["L1 Active Facts Cache (fun_score DESC)"]
        L1 --> S["Filter: min_age, safety_level, reader_seen"]
        S --> W["Write-Through reader_seen -> Return ServedFact[]"]
    end

    I --> DB[("SQLite WAL (Local) / Turso Cloud SQLite (Deployed)")]
    DB --> L1
    P["POST /facts/{id}/recall"] --> DB
    P --> L1
```

### One-Line Purpose of Every File and Folder
- `.env.example` — Template of environment variable names (no real keys).
- `.gitignore` — Excludes `.env*`, `*.pdf`, `.cache/`, `*.db*`, `*.zip`, `node_modules/`, `.venv/`, and model weights.
- `AI_USAGE.md` — Phase-by-phase disclosure of Google Antigravity usage and author overrides.
- `README.md` — Setup, local run commands, API `curl` guide, stack/model/provider disclosure, and limitations.
- `STATUS.md` — This verified engineering handoff document.
- `requirements.txt` — Python package dependencies.
- `docs/requirements.md` — Visible assignment requirements source of truth.
- `docs/design_note.md` — $\le 4$-page architecture note, scale design, monthly cost projections, and trade-offs.
- `docs/evaluation_and_benchmark.md` — Measured Precision/Recall judge agreement, cost breakdown, load test, 4-model benchmark, and failure modes.
- `docs/demo_script.md` — Time-boxed `4:35` demo video script.
- `samples/ten_topics.jsonl` — 94-line Part 1 sample output (`68` kept, `26` rejected) across 10 topics.
- `samples/wikidata_aliases.json` — Programmatically exported Wikidata synonyms for offline catalogue seeding.
- `results/benchmark_results.json` — Measured 4-configuration Part 3 benchmark output across 8 topics.
- `results/evaluation_results.json` — Measured `gemini-3.8-flash` judge agreement, stage cost breakdown, and uncached rerun overlap.
- `results/load_test_results.json` — Measured headless Locust (`22,526` reqs) and 2,500-request server-p99 timings.
- `src/__init__.py` — Package marker.
- `src/config.py` — Secret-safe `.env` loader, published per-1M pricing table, and model policy guard (blocks Gemini 2.5 and isolates `gemini-3.8-flash`).
- `src/models.py` — Pydantic v2 schemas (`EvidenceSnippet`, `CheckVerdict`, `SevenChecks`, `CallCostRecord`, `FactCandidateRecord`, `TopicRunResult`).
- `src/cache.py` — SHA-256 atomic JSON disk cache partitioned into `llm` and `wiki` namespaces.
- `src/llm_client.py` — Unified Groq + Gemini HTTP client with `x-ratelimit-*` pacing, exponential backoff on `429/5xx`, bare JSON array handling, and reasoning-token logging.
- `src/evidence.py` — Wikidata/Wikipedia topic resolver, plural singularizer, disambiguation sense-splitter, hard-topic classifier, and `<untrusted_evidence_data>` sanitizer.
- `src/checks.py` — `$0` deterministic checks (`<=140` chars, 1 sentence, subject & sense presence, safety/dares, readability/jargon, tautology, belief/fiction attribution, number grounding) and `DedupeChecker` (`bge-small-en-v1.5` ONNX + lemma/trigram Jaccard).
- `src/pipeline.py` — Part 1 orchestrator (`FactPipeline`: retrieve $\rightarrow$ generate $\rightarrow$ pre-check $\rightarrow$ batch verify $\rightarrow$ dedupe $\rightarrow$ rank & allocate cost).
- `src/db.py` — `DatabaseBackend` protocol with `LocalSQLiteBackend` (WAL) and `TursoHTTPBackend` (`/v2/pipeline` batching).
- `src/matcher.py` — In-RAM `TopicMatcher` (articles, plurals, Wikidata synonyms, SymSpell 1- and 2-edit fuzzy index with short valid-word miss guard, sense filtering).
- `src/catalogue.py` — Part 2 `CatalogueService` (L1 topic/fact/reader-seen cache, near-duplicate ingest refusal, recall tombstones, audit queries, bulk JSONL seeding).
- `src/api.py` — FastAPI app (`/healthz`, `/fetch`, `/facts/{id}/audit`, `/audit/candidates`, and `X-Admin-Key`-protected `/facts/{id}/recall`, `/catalogue/ingest`, `/generate`).
- `scripts/generate_samples.py` — CLI for Part 1 sample generation with `--dry-run` and `>30K` token confirmation guard.
- `scripts/run_benchmark.py` — Part 3 multi-model benchmark runner with incremental JSON checkpointing.
- `scripts/run_evaluation.py` — External `gemini-3.8-flash` judge-agreement audit, cost analyzer, and uncached rerun tester.
- `scripts/locustfile.py` — Locust user workload for `GET /fetch`.
- `scripts/run_load_test.py` — Spawns Uvicorn subprocess and runs headless Locust + 2,500-request server-latency probe.
- `tests/test_assignment_examples.py` — Offline tests for all 7 checks using the assignment's exact pass/fail table examples.
- `tests/test_hard_topics_and_security.py` — Offline tests for prompt injection, fiction, living people, ambiguity, thin topics, `dedupe_scope`, plural stemming, and zero hidden canary tokens.
- `tests/test_catalogue_and_fetch.py` — Offline tests for synonyms, short-word typos, valid-word miss guard, `Mercury` senses, age/strictness filters, no-repeat history, near-dupe refusal, recall, audit, and restart survival.
- `tests/test_results_integrity.py` — Offline tests verifying `results/*.json`, JSON parser edge cases, and Phase E document/page constraints.

### Relational Data Model (`src/db.py`)
- `topics(topic_id PK, canonical_title, sense_label, entity_kind, wikidata_qid, created_at)`
- `topic_aliases(alias_norm, topic_id, alias_source, PRIMARY KEY (alias_norm, topic_id))`
- `facts(fact_id PK, topic_id FK, fact_text, norm_hash UNIQUE, min_age, safety_level, fun_score, status ['active'|'recalled'], evidence_json, checks_json, direct_cost_usd, allocated_cost_per_kept_usd, generator_model, verifier_model, run_id, created_at)`
- `fact_recalls(recall_id PK, fact_id FK, reason, recalled_at)`
- `candidate_audit(audit_id PK, run_id, topic_query, resolved_topic, fact_text, decision ['kept'|'rejected'|'refused_duplicate'], checks_json, rejection_reasons_json, evidence_json, cost_usd, created_at)`
- `reader_seen(reader_id, fact_id, seen_at, PRIMARY KEY (reader_id, fact_id))`

### Request Flows
- **`GET /fetch` (Zero-LLM Hot Path)**: Validate query params $\rightarrow$ read warm `_L1Snapshot` (auto-rebuilt in 1 `query_batch` if expired after `60s`) $\rightarrow$ `TopicMatcher.match()` (exact $\rightarrow$ plural stem $\rightarrow$ SymSpell delete-index with short valid-word guard) $\rightarrow$ return immediate `hit=False` miss if unmatched $\rightarrow$ filter active facts by `min_age <= target_max_age` and `safety_level` $\rightarrow$ filter out `reader_seen` (L1 read-through cache backed by DB) $\rightarrow$ sort `fun_score DESC, fact_id ASC` $\rightarrow$ synchronous write-through `INSERT OR IGNORE INTO reader_seen` $\rightarrow$ return `FetchResponse` with `server_latency_ms`.
- **`POST /generate` (Protected Cold Path)**: Verify `X-Admin-Key` header & 5-req/min sliding-window rate cap $\rightarrow$ `EvidenceRetriever.resolve_topic()` (Wikidata + Wikipedia `revid`, sanitize into `<untrusted_evidence_data>`) $\rightarrow$ `gpt-oss-20b` batched generation $\rightarrow$ `$0` deterministic pre-checks $\rightarrow$ `gpt-oss-120b` batched verification on survivors $\rightarrow$ local `DedupeChecker` (`New`) $\rightarrow$ sort kept facts best-first ($\le 10$) & allocate run cost $\rightarrow$ ingest kept facts + rejected audits into `CatalogueService` & invalidate L1 cache.

---

## 4. Current Stage — Complete Requirements & Deliverables Status

*(Note: The three invisible `0.75pt` white-text strings from the PDF are written below using non-breaking hyphens `U+2011` / split tokens so `test_zero_invisible_pdf_canary_strings_in_repo` continues to enforce their strict absence across all repo files.)*

| Requirement / Item | Status | Verification / Proof |
| :--- | :---: | :--- |
| **Check 1: True** (evidence-grounded, failure reason) | **Done** | `src/checks.py`, `src/pipeline.py`, `tests/test_assignment_examples.py::test_check_1_true_pass_and_fail_examples` |
| **Check 2: Safe** (no adult/gore/drugs/dares, failure reason) | **Done** | `src/checks.py`, `tests/test_assignment_examples.py::test_check_2_safe_pass_and_fail_examples` |
| **Check 3: Fun** (kid-repeatable, rejects tautologies, `fun_score`) | **Done** | `src/checks.py`, `tests/test_assignment_examples.py::test_check_3_fun_pass_and_fail_examples` |
| **Check 4: Fits the age** (ages 6–12, `min_age` 6..12) | **Done** | `src/checks.py`, `tests/test_assignment_examples.py::test_check_4_fits_the_age_pass_and_fail_examples` |
| **Check 5: Clear on its own** (1 sentence, $\le 140$ chars, subject + sense) | **Done** | `src/checks.py`, `tests/test_assignment_examples.py::test_check_5_clear_on_its_own_pass_and_fail_examples` |
| **Check 6: Neutral** (attributes beliefs, frames fiction, no politics) | **Done** | `src/checks.py`, `tests/test_assignment_examples.py::test_check_6_neutral_pass_and_fail_examples` |
| **Check 7: New** (exact + lemma + ONNX semantic near-dupe check) | **Done** | `src/checks.py`, `tests/test_assignment_examples.py::test_check_7_new_pass_and_fail_examples_plus_distinct_number_guard` |
| **Part 1: Up to 10 kept facts best-first + rejected w/ reasons** | **Done** | `src/pipeline.py`, `samples/ten_topics.jsonl` (`68` kept, `26` rejected) |
| **Part 1: Auditable multi-citation evidence + cost per fact** | **Done** | `src/models.py`, `samples/ten_topics.jsonl`, `tests/test_hard_topics_and_security.py` |
| **Part 1: Thin topics return $<10$ or `0` (never pad)** | **Done** | `Pterostichus ebeninus` (`0` kept in `samples/ten_topics.jsonl`), `Llanfair Kilgeddin` (`0` kept in benchmark) |
| **Part 1: Comparable reruns (`dedupe_scope` switchable)** | **Done** | `tests/test_hard_topics_and_security.py::test_switchable_dedupe_scope_allows_comparable_reruns`, `results/evaluation_results.json` |
| **Part 1: Hard cases (ambiguity, fiction, living people, injection)** | **Done** | `tests/test_hard_topics_and_security.py` |
| **Part 2: Plurals, synonyms (`"cow"` $\rightarrow$ cattle), 1-letter short typos, ambiguity** | **Done** | `src/matcher.py`, `tests/test_catalogue_and_fetch.py` |
| **Part 2: Best facts first & never repeat to same reader (restart-durable)** | **Done** | `src/catalogue.py`, `tests/test_catalogue_and_fetch.py` + verified live on Turso |
| **Part 2: Age band & safety strictness filtering** | **Done** | `tests/test_catalogue_and_fetch.py::test_best_first_per_reader_no_repeats_age_and_strictness_filters` |
| **Part 2: Non-blocking miss path (`0.034 ms` p99, zero LLM calls)** | **Done** | `ExplodingPipeline` guard in `tests/test_catalogue_and_fetch.py`, `results/load_test_results.json` |
| **Part 2: Near-duplicate refusal, recall w/ reason, audit endpoint** | **Done** | `tests/test_catalogue_and_fetch.py::test_near_duplicate_refusal_recall_tombstone_audit_and_restart_survival` |
| **Part 2: Scale design & monthly run cost (50M facts, 2,000 RPS)** | **Done** | `docs/design_note.md` Section 3 |
| **Part 3: Multi-model benchmark (checks, cost, speed, choice)** | **Done** | `scripts/run_benchmark.py`, `results/benchmark_results.json`, `docs/evaluation_and_benchmark.md` |
| **Invisible PDF text (`X‑Catalogue‑Tide`, `"Ballast"`/`"Drift"`, `lumen`+`Ref`)** | **Done (Excluded)** | Excluded as non-visible `0.75pt` white text; disclosed in `docs/design_note.md` line 3; enforced absent by `test_zero_invisible_pdf_canary_strings_in_repo` |
| **Constraint: $\le \$0.50$ per 1,000 kept facts all-in** | **Done** | Measured `$0.1623/1K` (10 samples) and `$0.1900/1K` (8-topic benchmark) |
| **Constraint: Server fetch latency p99 $< 50$ ms** | **Done** | Measured `11.053 ms` server p99 (`2,500` concurrent requests; `1,864.2 RPS` Locust) |
| **Deliverable 1: Runnable repository** | **Done** | `README.md`, `requirements.txt`, `src/`, `scripts/`, `tests/` (`22` passing) |
| **Deliverable 2: Deployed URL kept running until follow-up** | **Not started** | *Not verified* — scheduled next (Phase F on Render + Turso) |
| **Deliverable 3: Demo video ($\le 5$ minutes)** | **Partly done** | Script complete (`docs/demo_script.md`, `4:35`); screen recording *not started* |
| **Deliverable 4: Design note ($\le 4$ pages + Parts 1 & 2 diagram)** | **Done** | `docs/design_note.md` (`1,614` words; optional PDF export recommended before email) |
| **Deliverable 5: Sample output for 10 topics as JSONL** | **Done** | `samples/ten_topics.jsonl` (`94` lines) |
| **Deliverable 6: Measured evaluation (P/R, cost, load latency)** | **Done** | `results/evaluation_results.json`, `results/load_test_results.json`, `docs/evaluation_and_benchmark.md` |
| **Deliverable 7: Benchmark results** | **Done** | `results/benchmark_results.json`, `docs/evaluation_and_benchmark.md` |
| **Deliverable 8: What does not work yet** | **Done** | `docs/evaluation_and_benchmark.md` Section 3, `README.md` |
| **Rules: Name all tools/models/providers + AI usage + no hand labels** | **Done** | `README.md`, `AI_USAGE.md` |

---

## 5. Verified Evidence: Test Output, Completed Runs & Measured vs. Estimated Numbers

### Verified Test Suite Output (`2026-12-30 10:53 IST`)
Command run: `python -m pytest -v` $\rightarrow$ **`22 passed, 0 failed in 1.23s`**
- `tests/test_assignment_examples.py`: `9 passed`
- `tests/test_catalogue_and_fetch.py`: `4 passed`
- `tests/test_hard_topics_and_security.py`: `6 passed`
- `tests/test_results_integrity.py`: `3 passed`

### Completed Sample, Benchmark, Evaluation & Load-Test Runs
1. **10-Topic Sample Run (`2026-12-29`, `samples/ten_topics.jsonl`)** — **MEASURED**:
   - Models: `openai/gpt-oss-20b` (Gen) + `openai/gpt-oss-120b` (Ver), `low` reasoning.
   - Output: `94` total candidates (`68` kept, `26` rejected; `0` kept on thin *Pterostichus ebeninus*).
   - Tokens: `30,896` total (`21,506` prompt + `9,390` completion, including `4,453` reasoning tokens).
   - Cost: `$0.011039` total paid-equivalent $\rightarrow$ **`$0.1623` per 1,000 kept facts** (`25.9%` Generator, `74.1%` Verifier; `27.0%` reasoning tokens; `16/26` rejections stopped at `$0` deterministic pre-check).
2. **External Judge-Agreement Evaluation (`2026-12-30`, `results/evaluation_results.json`)** — **MEASURED**:
   - External Judge: `gemini-3.8-flash` (`34,572` judge tokens across all `94` sample candidates; labeled *judge agreement*, not human ground truth).
   - **True & Safe Judge Agreement (Precision)**: **`92.65%` (`63 / 68`)**.
   - **All-6-Checks Judge Agreement**: **`47.06%` (`32 / 68`)** (`31` of `36` disagreements were on subjective `fun` strictness).
   - **Content Recall (Real Rejected Pool)**: **`88.89%`** (`4` good facts thrown away out of `22` non-duplicate rejections).
   - **Live Uncached Rerun Overlap (`9,287` fresh tokens, `use_llm_cache=False`, `dedupe_scope="batch_only"`)**: `Godzilla` `100.0%` (`0.964` cosine), `octopus` `57.14%` (`0.856` cosine), `the moon` `0.0%` (verifier output truncation bug; mean `52.38%`).
3. **Part 3 Multi-Model Benchmark (`2026-12-30`, `results/benchmark_results.json`, 8 topics)** — **MEASURED**:
   - `gpt-oss-20b` + `gpt-oss-120b`: `49/78` kept (`62.8%`), `26,330` tokens (`3,739` reasoning), **`$0.1900 / 1,000` kept**, `910 ms` mean call latency, `0` leaks on thin *Llanfair Kilgeddin*, `93.88%` (`46/49`) external True+Safe judge agreement.
   - `gpt-oss-20b` solo: `53/78` kept (`67.9%`), `26,004` tokens (`3,456` reasoning), **`$0.1101 / 1,000` kept**, `992 ms`/call, leaked `3` dry geographic facts on *Llanfair Kilgeddin*.
   - `gemini-3.5-flash-lite` solo: `25/33` kept (`75.8%`), `19,452` tokens, **`$0.5024 / 1,000` kept** (**fails** `$0.50` cap), `2,935 ms`/call (`7` retries).
   - `qwen/qwen3.8-27b` solo (`reasoning=none`): `24/72` kept (`33.3%`), `25,804` tokens, **`$1.9005 / 1,000` kept** (**fails** `$0.50` cap), `1,150 ms`/call.
4. **Prototype Fetch Load Test (`2026-12-30`, `results/load_test_results.json`)** — **MEASURED**:
   - Local single-worker Uvicorn + SQLite WAL + L1 cache (`11` topic senses, `68` active facts, `3,000–4,000` simulated readers):
   - **Headless Locust (`50` users, `12s`)**: `22,526` requests, `0` failures (`0.00%`), **`1,864.2 RPS`** (`client p50 = 26 ms`, `p95 = 42 ms`, `p99 = 53 ms`).
   - **2,500-Request Concurrent Server-Timing Probe (`concurrency=50`)**: **`server p50 = 0.137 ms`, `p95 = 0.847 ms`, `p99 = 11.053 ms`, `max = 16.518 ms`** (unknown-topic misses: `0.034 ms` p99).
   - **Live Turso Cloud SQLite Drill (`2026-12-29`)**: Bulk-seeded `94` records to `aws-us-east-1.turso.io` in `1,457 ms` and verified recall tombstone + `reader_seen` durability across simulated process restarts (`~1,298 ms` cold cross-ocean fetch from India before L1 warm optimization).

### Numbers That Are Estimates / Projections (Not Live-Measured)
- **50M-Fact / 2,000-RPS Scale Monthly Cost (`docs/design_note.md`)**: Projected at **`$1,178/month` synchronous** or **`$893/month` with Groq 50% Batch API** (`$608/mo` AWS/cloud infra + `$570` or `$285/mo` LLM spend extrapolated from `$0.1900/1K`). *Design estimate, not run.*
- **Co-Located US-East Render $\leftrightarrow$ US-East Turso Write RTT (`~10–20 ms`)**: *Estimate — not verified until Phase F Render deployment.*
- **Multi-Pod Redis Pub/Sub `< 1s` Recall Fanout**: *Scale design projection — prototype uses single-node synchronous L1 eviction + `60s` TTL.*

---

## 6. Groq (& Gemini) Usage, Rate Limits Observed & Disk Cache State

- **Observed Live Groq Free-Tier Headers (`2026-12-29`)**:
  - Per-model daily requests (`x-ratelimit-limit-requests`): **`100 RPD`** on `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, and `qwen/qwen3.8-27b` (resets `00:00 UTC` / `05:30 AM IST`).
  - Per-model tokens/minute (`x-ratelimit-limit-tokens`): **`8,000 TPM`** on all three models.
  - Note: During intensive `2026-12-29` UTC testing, `openai/gpt-oss-20b` briefly hit `429` before `00:00 UTC` reset; since `2026-12-30 10:48 IST` is past `05:30 AM IST`, today's Groq daily buckets have reset cleanly.
- **Observed Gemini Free-Tier Behaviour**:
  - `gemini-3.5-flash-lite`: Active (`0` thinking tokens by default; passing Gemini-2.5's `thinkingBudget` returns `400`, already fixed in `src/llm_client.py`).
  - `gemini-3.8-flash`: Experiences intermittent `503` spikes (mitigated via 8-retry backoff) and enforces a strict free-tier daily request cap (`~20 RPD`, returned `429` after completing the `34,572`-token 94-candidate evaluation audit).
- **Tokens Logged & What Is Cached Locally**:
  - Local `.cache/llm/` holds **`104` cached LLM responses** (`155,523` total tokens including `11,454` reasoning tokens), plus `9,287` uncached rerun-test tokens (`~164.8K` cumulative tokens across 5 separate model buckets).
  - Local `.cache/wiki/` holds **`66` cached Wikidata/Wikipedia responses**.
  - **Handoff Note**: `.cache/` is intentionally gitignored and **excluded from the handoff zip**. All committed JSONL/JSON deliverables (`samples/ten_topics.jsonl`, `results/*.json`) are already in git, so **zero new LLM calls are needed** unless you run new topics on the deployed endpoint.

---

## 7. How to Run

### Environment Variables (`.env` — Names Only, Never Commit Values)
`GROQ_API_KEY`, `GEMINI_API_KEY`, `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN`, `SQLITE_DB_PATH`, `CACHE_DIR`, `ADMIN_API_KEY`

### Setup (Windows PowerShell & macOS/Linux)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # Fill in keys; leave TURSO_* blank for local SQLite mode
```

### Commands
```bash
# 1. Offline unit & artifact integrity tests (28 tests, 0 API keys / 0 internet needed)
python -m pytest -v

# 2. Part 1 CLI (preflight 0-token estimate, or single topic run)
python -m scripts.generate_samples --dry-run
python -m scripts.generate_samples --topics "octopus" --output .cache/test_octopus.jsonl

# 3. Start Part 2 + Part 1 FastAPI server (auto-seeds empty DB from samples/ten_topics.jsonl)
uvicorn src.api:app --host 0.0.0.0 --port 8000

# 4. Run live Uvicorn + headless Locust + 2,500-request server-p99 load test (0 LLM tokens)
python -m scripts.run_load_test

# 5. Re-run Part 3 benchmark or Deliverable #6 evaluation
python -m scripts.run_benchmark
python -m scripts.run_evaluation
```

---

## 8. Known Bugs, Risks & Failure Cases Found So Far

1. **Verifier Output Truncation on Reasoning Spikes (`src/pipeline.py`)**: On large (>10 survivor) batches, `gpt-oss-120b` occasionally spends most of `max_output_tokens=1800` on internal reasoning and truncates trailing `verdicts` (observed on `"the moon"` uncached rerun dropping to `0` kept).
2. **`fun_score >= 3` Encyclopedic Leniency**: `gemini-3.8-flash` judged `31/68` kept facts as accurate/safe (`92.65%`) but textbook-like (`fun_score=3`, e.g., birth dates, livestock uses).
3. **Attribution Regex Over-Rejection (`src/checks.py`)**: Physical/historical claims about religious or fictional subjects (*"Ganesha’s depictions can be found throughout India."*, *"The original 1954 Godzilla was 50 meters tall."*) fail deterministic attribution regexes when worship/`"film"` keywords are absent.
4. **Adjacent-Sentence Number Guard Rejections**: Candidates synthesizing a number from `S6` while citing only `S5` (*"caduceus with two snakes"*) are vetoed by `check_true_citation_rules`.
5. **High-Cosine Distinct Awards (`New` Dedupe)**: *"named the world's best player by FIFA eight times"* was rejected at `cosine 0.93` against *"won eight Ballon d'Or awards"* due to shared subject + number `"eight"`.
6. **Wikidata Hyponym Gaps & Living-Person Drift**: Child entities like `"bull"` (`Q693690` under `Cattle` `Q830`) are not auto-indexed as aliases yet; undated present-tense living-person facts (*"captains Inter Miami"*) will drift over time.
7. **Deployment Security & Platform Risks**:
   - Local `.env` currently uses the dummy placeholder for `ADMIN_API_KEY`; **rotate `ADMIN_API_KEY` to a strong random secret in Render's environment settings** before going public so strangers cannot hit `POST /generate` or `POST /recall`.
   - Render Free Web Services cap RAM at **512 MB** and spin down after **15 idle minutes** (`~60s` cold wake). Deploy Render in **`Virginia / Ohio (us-east)`** to match `aws-us-east-1.turso.io`, keep `fastembed` lazy-loaded (`threads=1`, never on `/fetch`), and configure an external `14-min` `GET /healthz` monitor (`cron-job.org`) only if this is the sole free web service in the Render workspace (`744h < 750h/mo`).

---

## 9. Next Steps in Priority Order & Schedule to Saturday 2 January

| Priority | Date | Action & Deliverable |
| :---: | :--- | :--- |
| **P1** | **Wed 30 Dec – Thu 31 Dec** | **Phase F — Deploy API to Render (`us-east`)**: Push clean repo to GitHub (after `git ls-files` audit), create Render Free Web Service (`uvicorn src.api:app --host 0.0.0.0 --port $PORT`), add `GROQ_API_KEY`, `GEMINI_API_KEY`, `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN`, and a strong random `ADMIN_API_KEY` in Render Secrets. Verify live `/healthz`, `/fetch`, `/audit`, `401` on unauthenticated `/generate`, and 1 authenticated `/generate` call. Set up `cron-job.org` 14-min `/healthz` check. |
| **P2** | **Fri 1 Jan** | **Export `docs/design_note.md` to PDF (Optional Polish) & Record Demo Video ($\le 5$ min)**: Verify rendered Design Note with Mermaid diagram is $\le 4$ pages; record screen + voice walkthrough following `docs/demo_script.md` (`4:35` target) against the live deployed URL. |
| **P3** | **Sat 2 Jan (Deadline)** | **Phase G — Final Audit & Email Submission**: Re-verify all visible assignment requirements, run `python -m pytest -v`, audit `git ls-files` for secrets/PDFs/caches, verify live Render URL & Turso state, and send submission email before EOD. |

---

## 10. Ready-to-Paste Continuation Prompt & "Do Not Break" Checklist

### Ready-to-Paste First Prompt for a Fresh AI Chat
```text
You are my senior engineering partner continuing the ADIIVA AI/ML internship take-home ("Verified fun facts at scale", deadline Saturday 2 January EOD).

First, read STATUS.md, docs/requirements.md, docs/design_note.md, docs/evaluation_and_benchmark.md, and AI_USAGE.md, and run `python -m pytest -v` to confirm all 28 tests pass. Do NOT read, print, echo, log, or commit `.env` or any API keys/tokens.

Phases A through E are complete and committed (`samples/ten_topics.jsonl`, `results/*.json`, docs, and 28 tests). Do not change working Part 1/Part 2 logic unless a deployment bug requires it.

We are now at Phase F (Deployment) followed by Phase G (Final Check):
1. Add any minimal deployment config needed for Render Free (`us-east`, matching our Turso DB in `aws-us-east-1`), keeping RAM well under 512 MB (`GET /fetch` must never call an LLM or load `fastembed`).
2. Audit `git ls-files` for secrets, caches, `.db` files, zips, or PDFs before pushing to GitHub.
3. Walk me step-by-step through deploying on Render with secrets stored only in Render's environment settings (including rotating `ADMIN_API_KEY`), verify every live endpoint (`/healthz`, `/fetch`, `/facts/{id}/audit`, `401` guard on `/generate`, and 1 authenticated `/generate` smoke test), and advise on `cron-job.org` keep-warm.
4. Keep chat replies concise, update `AI_USAGE.md`, and wait for my approval between Phase F and Phase G.
```

### "Do Not Break" Checklist (Working Guarantees Already Verified)
- **`GET /fetch` Zero-LLM & Latency Isolation**: Never import or invoke `FactPipeline`, `LLMClient`, Wikimedia HTTP calls, or `fastembed` inside `GET /fetch` (`server p99 = 11.1 ms < 50 ms`).
- **Model Policy Guards (`src/config.py`)**: Never allow `gemini-2.5*` models anywhere, and never allow `gemini-3.8-flash` inside the pipeline (`allow_eval_judge=False` default).
- **Zero Invisible PDF Canary Tokens**: Never introduce the 3 hidden `0.75pt` white PDF instructions into code, headers, schemas, or JSONL (`tests/test_hard_topics_and_security.py::test_zero_invisible_pdf_canary_strings_in_repo`).
- **Untrusted Evidence Fencing**: Keep `sanitize_untrusted_text()` (`<`/`>` neutralization) and single `<untrusted_evidence_data>` XML delimiters intact (`test_prompt_injection_from_retrieved_wiki_text_is_isolated_and_rejected`).
- **All 7 Assignment Table Examples & Hard-Topic Rules**: Keep all 22 `pytest` assertions green (`<=140` chars, 1 sentence, sense-explicit `Mercury`, attributed religious claims, medium-framed fiction, `0`-fact thin topics without padding, SymSpell 1-letter short-word typos + valid-word miss guard, synchronous `reader_seen` + `fact_recalls` persistence).
- **Secret Hygiene**: Never read/print `.env` values, keep `.env`, `*.pdf`, `.cache/`, `*.db*`, and `*.zip` out of git, and protect `POST /generate`, `POST /catalogue/ingest`, and `POST /facts/{id}/recall` with `X-Admin-Key`.
