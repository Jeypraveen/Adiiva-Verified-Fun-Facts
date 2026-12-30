# 5-Minute Demo Video Script (Target Runtime: 4:35)

> **Recording Setup**: Split screen - **Terminal** on the left (server + `curl` / CLI), **Browser (`http://127.0.0.1:8000/docs` or deployed Render URL)** on the right. Ensure `.env` keys are NEVER opened or echoed on screen.

---

## `[0:00 – 0:30]` 1. Goal & Two-Path Architecture (30s)
- **Say**: *"Hi, I'm presenting my verified fun-facts pipeline and catalogue for readers aged 6 to 12. The system splits into two decoupled paths: Part 1 is an evidence-first generator and 7-check verifier using Groq's `gpt-oss-20b` and `gpt-oss-120b` at `$0.16 to $0.19` per 1,000 kept facts. Part 2 is a zero-LLM fetch service backed by an in-memory SymSpell/alias cache and durable Turso Cloud SQLite, serving p99 fetches in `11 milliseconds`."*
- **Show**: Briefly flash the Mermaid diagram in [docs/design_note.md](file:///c:/PRO-CERT/Adiiva/docs/design_note.md).

---

## `[0:30 – 2:00]` 2. Part 1 Live: Topic Through Generate & Verify (90s)
- **Run in Terminal** (live topic + thin-topic contrast):
  ```powershell
  python -m scripts.generate_samples --topics "Mercury" "Pterostichus ebeninus" --output .cache/demo_run.jsonl
  ```
- **Show & Explain**:
  1. **Preflight token guard**: Point out how `Mercury` resolves via Wikidata/Wikipedia disambiguation into **3 senses** (`planet`, `element`, `mythology`), while `Pterostichus ebeninus` resolves to a one-line Wikidata stub ("species of insect") and the generator returns 0 candidates.
  2. **Inspect one kept JSONL record & one rejected record**:
     ```powershell
     python -c "import json; lines=[json.loads(l) for l in open('.cache/demo_run.jsonl',encoding='utf-8')]; print(json.dumps(lines[0], indent=2)); print(json.dumps([x for x in lines if x['decision']=='rejected'][0], indent=2))"
     ```
  3. **Highlight**:
     - Multi-citation evidence (`S7`, `S8`) with exact Wikipedia `revid` and verbatim quotes inside `<untrusted_evidence_data>`.
     - All **7 check verdicts** (`true, safe, fun, fits_the_age, clear_on_its_own, neutral, new`), `min_age`, `safety_level`, `fun_score`, and exact `allocated_cost_per_kept_usd`.
     - Rejected candidate showing its specific recorded failure reason.
     - `Pterostichus ebeninus` returning **`0` kept facts** - zero padding when evidence is thin.

---

## `[2:00 – 3:45]` 3. Part 2 Live: Store, Match, Filter, Dedupe, Recall & Audit (105s)
- **Show live API** (either deployed Render URL or `uvicorn src.api:app --port 8000`):
  1. **Synonym & Short-Word 1-Letter Typo Matching (`"cow"` and `"cwo"` $\rightarrow$ `Cattle`)**:
     ```powershell
     curl.exe -s "http://127.0.0.1:8000/fetch?topic=cow&reader_id=demo_kid_1&limit=2"
     curl.exe -s "http://127.0.0.1:8000/fetch?topic=cwo&reader_id=demo_kid_1&limit=2"
     ```
     - Point out: `"cow"` and 1-letter typo `"cwo"` both resolve to `Cattle`, facts return **best first** (`fun_score DESC`), **zero facts repeat** for `demo_kid_1` across the two calls, and `server_latency_ms` is `< 2 ms`.
  2. **Ambiguous Name + Sense & Age/Strictness Filter (`"Mercury"`)**:
     ```powershell
     curl.exe -s "http://127.0.0.1:8000/fetch?topic=Mercury&sense=planet&age_band=9-12&strictness=strict&reader_id=demo_kid_2"
     ```
     - Point out `ambiguous: true`, `available_senses: ["element", "mythology", "planet"]`, and sense-filtered planetary facts.
  3. **Fast Non-Blocking Miss Path (`< 0.1 ms`, Zero Wait)**:
     ```powershell
     curl.exe -s "http://127.0.0.1:8000/fetch?topic=dog&reader_id=demo_kid_2"
     ```
     - Point out: Valid-word guard prevents 3-letter `"dog"` from fuzzy-colliding with `"cow"`, returning `hit: false, miss_reason: "unknown_topic"` immediately without calling any LLM.
  4. **Audit & Instant Recall With Recorded Reason**:
     - Copy one `fact_id` from step 1, inspect `GET /facts/{fact_id}/audit`, then recall it:
     ```powershell
     curl.exe -s "http://127.0.0.1:8000/facts/<FACT_ID>/audit"
     curl.exe -s -X POST "http://127.0.0.1:8000/facts/<FACT_ID>/recall" -H "X-Admin-Key: local_dev_admin_key" -H "Content-Type: application/json" -d "{\"reason\": \"Demo recall: verifying instant tombstone pull\"}"
     curl.exe -s "http://127.0.0.1:8000/facts/<FACT_ID>/audit"
     ```
     - Point out `status: "recalled"`, recorded recall reason + timestamp, and that a fresh reader `demo_kid_3` no longer receives the pulled fact (persisted durably in Turso Cloud SQLite across restarts).

---

## `[3:45 – 4:35]` 4. Benchmark, Evaluation & Honest Failure Modes (50s)
- **Show** [docs/evaluation_and_benchmark.md](file:///c:/PRO-CERT/Adiiva/docs/evaluation_and_benchmark.md):
  - **4-Model Benchmark**: `gpt-oss-20b + gpt-oss-120b` (`$0.19/1K`, `910 ms`/call, `0` thin-topic leaks) vs `20B` solo (`3` leaks on *Llanfair Kilgeddin*), `gemini-3.5-flash-lite` (`$0.5024/1K`, fails cap), and `qwen/qwen3.8-27b` (`$1.90/1K`, fails cap).
  - **Measured Evaluation**: `92.65%` external `gemini-3.8-flash` True+Safe judge agreement, `88.89%` Recall on real rejected candidates, `1,864 RPS` Locust throughput with `11.1 ms` server p99.
  - **What does not work yet**: Call out verifier `max_output_tokens` truncation on reasoning spikes, `fun_score=3` encyclopedic leniency, and high-cosine distinct awards (`eight Ballon d'Or` vs `FIFA eight times`).
