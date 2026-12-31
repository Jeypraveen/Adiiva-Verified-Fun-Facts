# 5-Minute Demo Video Script (Target Runtime: 4:35)

> **Recording Setup**: Split screen - **Terminal** on the left (`curl` / CLI), **Browser (`https://adiiva-verified-fun-facts.onrender.com` playground and `/docs`)** on the right. Before recording (off-screen), export `$env:ADMIN_API_KEY` in the shell so the value is never opened, typed, or echoed on screen.
>
> **The recall in section 3.4 can only be filmed once.** Recall is idempotent by design: a second `POST /facts/{id}/recall` returns the original tombstone with `already_recalled: true` and writes nothing new, and the fact stays gone from `/fetch`. So the "watch it disappear" moment exists exactly once on this fact. **Film section 3.4 last, in a single take.** If you need another take afterwards, say on camera that the fact was already recalled during the previous take and show `already_recalled: true` - that is still a correct demonstration of idempotence, just a different one.
>
> **Warm the service first.** Render Free sleeps after 15 idle minutes and takes roughly 20-60 seconds to wake. Hit `/healthz` once before recording, or keep an external 10-minute pinger running, so no clip opens with a hang.
>
> **Say the cow fact was left active on purpose.** It is factually wrong - the trailing `"so they're very active"` clause is unsupported by its evidence - and the external judge flagged it. It was deliberately left serving so this recall could be demonstrated live; the other 7 judge-flagged facts were already recalled. Say so aloud, or a reviewer who checks the live service before watching the video sees a false fact being served to children and reads it as an escaped error rather than a staged demo.

---

## `[0:00 - 0:30]` 1. Goal & Two-Path Architecture (30s)
- **Say**: *"Hi, I'm presenting my verified fun-facts pipeline and catalogue for readers aged 6 to 12. Part 1 is an evidence-first generator and 7-check verifier using Groq's `gpt-oss-20b` and `gpt-oss-120b` at `$0.31 to $0.34` per 1,000 kept facts - imputed from published paid rates, since both runs were on free tiers that bill zero, and that is a mean: one topic, `cow`, already costs `$0.77` per 1,000. Part 2 is a zero-LLM fetch service backed by an in-memory alias/SymSpell matcher, per-topic LRU cache, and durable Turso Cloud SQLite. In our 2,500-request probe at `381 RPS`, local server `p99` was `34.9 milliseconds`, but the client side of that same probe saw `p99` of `585 milliseconds`; our `1,412 RPS` Locust run measured only client latency (`p99` `95 milliseconds`), and `2,000 RPS` was not reached. Live on Render + Turso the server `p99` was `44.8 milliseconds` over only 30 requests."*
- **Show**: Flash the Mermaid diagram in [design_note.md](design_note.md).

---

## `[0:30 - 2:00]` 2. Part 1 Live: Topic Through Generate & Verify (90s)
- **Run in Terminal** (or via `POST /generate` in the live playground):
  ```powershell
  python -m scripts.generate_samples --topics "Mercury" "Pterostichus ebeninus" --output .cache/demo_run.jsonl --no-llm-cache
  ```
  (`--no-llm-cache` forces a real uncached run so the video shows live generation, about 15K tokens for these two topics on the Groq free tier; without the flag the answer is replayed from the disk cache.)
- **Show & Explain**:
  1. **Sense-split vs. thin-topic contrast**: `Mercury` splits via Wikipedia disambiguation into **3 senses** (`planet`, `element`, `mythology`), while obscure beetle `Pterostichus ebeninus` resolves to a 1-line Wikidata description and emits **`0` candidates** (`$0.000158` spent, zero padding).
  2. **Inspect one kept JSONL record & one rejected record**:
     ```powershell
     python -c "import json; lines=[json.loads(l) for l in open('samples/ten_topics.jsonl',encoding='utf-8')]; print(json.dumps(lines[0], indent=2)); print(json.dumps([x for x in lines if x['decision']=='rejected'][0], indent=2))"
     ```
  3. **Highlight**:
     - Section-scoped evidence quotes (`[Section Heading]`) with pinned Wikipedia `revid` inside `<untrusted_evidence_data>`.
     - All **7 check verdicts** (`true, safe, fun, fits_the_age, clear_on_its_own, neutral, new`), `min_age`, `safety_level`, `fun_score`, and `allocated_cost_per_kept_usd`.
     - Explicit failure reasons on rejected candidates (plus `over_topic_cap` when >10 candidates pass).

---

## `[2:00 - 3:45]` 3. Part 2 Live on Render + Turso: Match, Filter, Dedupe, Recall & Audit (105s)
- **Run against `https://adiiva-verified-fun-facts.onrender.com`**:
  1. **Synonym & Short-Word 1-Letter Typo Matching (`"cow"` and `"cwo"` -> `Cattle`)**:
     ```powershell
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=cow&reader_id=demo_kid_1&limit=2"
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=cwo&reader_id=demo_kid_1&limit=1"
     ```
     - Point out: `"cow"` and 1-letter typo `"cwo"` resolve to `Cattle`, facts return **best first** (`fun_score DESC`), **zero facts repeat** for `demo_kid_1` (atomic `INSERT OR IGNORE ... RETURNING` claim in Turso), and `server_latency_ms` stays under `50 ms`.
  1b. **Everyday Names & Irregular Plurals (optional, ~10s)**:
     ```powershell
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=bull&reader_id=demo_kid_1b&limit=1"
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=octopi&reader_id=demo_kid_1b&limit=1"
     ```
     - Point out: `"bull"` reaches `Cattle` through the seeded Wikidata alias set (it is an ordinary English word, so the common-word guard sends it straight past fuzzy matching - only an exact alias resolves it), and `"octopi"` reaches `Octopus` through the irregular-plural table (`match_strategy: "stemmed_alias"`), since at `0.714` similarity it sits below the `0.75` typo gate and no suffix rule derives it.
  2. **Ambiguous Name + Sense & Age/Strictness Filter (`"Mercury"`)**:
     ```powershell
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=Mercury&sense=planet&age_band=9-12&strictness=strict&reader_id=demo_kid_2"
     ```
     - Point out `ambiguous: true`, `available_senses: ["element", "mythology", "planet"]`, and sense-filtered planetary facts.
  3. **Non-Blocking Unknown-Topic Miss Path (`"dog"`, Zero LLM Calls)**:
     ```powershell
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=dog&reader_id=demo_kid_2"
     ```
     - Point out: Common-word guard prevents 3-letter `"dog"` from colliding with `"cow"`, recording demand in `topic_miss_queue` (`queued_for_generation: true`) and returning `hit: false, miss_reason: "unknown_topic"` immediately without calling any LLM.
  4. **Public Fact Audit & Live Admin Recall (`cow` Fact Ending `"so they're very active..."`)**:
     - Audit `fact_64908934fe01c8a6` (*"Cattle sleep only about four hours a day, so they're very active during the rest of the time."*), recall it live with reason `"unsupported clause"` using `$env:ADMIN_API_KEY` (never echoed; do not pass `-v`), then fetch `cow` with a new reader ID (`demo_kid_after_recall`) to prove it is gone:
     ```powershell
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/facts/fact_64908934fe01c8a6/audit"
     curl.exe -s -X POST "https://adiiva-verified-fun-facts.onrender.com/facts/fact_64908934fe01c8a6/recall" -H "X-Admin-Key: $env:ADMIN_API_KEY" -H "Content-Type: application/json" -d "{\"reason\": \"unsupported clause\"}"
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=cow&reader_id=demo_kid_after_recall&limit=5"
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/facts/fact_64908934fe01c8a6/audit"
     ```
     - Point out: `demo_kid_after_recall` receives only the 2 remaining `Cattle` facts (the recalled fact is gone immediately), `/audit` shows `status: "recalled"` with recorded reason `"unsupported clause"` persisted in Turso, and any future ingest citing that recalled evidence is held (`409`).

---

## `[3:45 - 4:35]` 4. Benchmark, Evaluation & Honest Failure Modes (50s)
- **Show** [evaluation_and_benchmark.md](evaluation_and_benchmark.md):
  - **4-Model Benchmark**: `gpt-oss-20b` solo (`$0.1756/1K`, `94.20%` True+Safe, `43.48%` All-6) matched or beat the deployed `20b + 120b` hybrid (`$0.3109/1K`, `93.22%` True+Safe, `42.37%` All-6) at lower cost, while `qwen/qwen3.8-27b` (`$1.6159/1K`) and `gemini-3.5-flash-lite` (`$0.6957/1K`) exceeded the `$0.50/1K` cap.
  - **Measured Evaluation**: `89.86%` (`62/69`) True+Safe and `34.78%` (`24/69`) All-6 external `gemini-3.8-flash` judge agreement, `66.67%` (`24/36`) content recall, `80.83%` directional (`82.83%` symmetric) uncached rerun overlap, and `34.9 ms` server `p99` in the `2,500`-request probe at `381 RPS` over `25,069` facts locally (the same probe's client `p99` was `585 ms`; `1,412 RPS` Locust measured client `p99 = 95 ms` only; `2,000 RPS` was not reached; `44.8 ms` server `p99` live on Render + Turso from 30 requests).
  - **What does not work yet**: Call out `fun_score = 3` leniency (including *Llanfair Kilgeddin* village padding), the `7 / 69` True/Safe slips (dropped hedges and 1 octopus `gonad` anatomy fact), scaled-number normalization (`"46 to 70 million"`), and low `min_age = 6` count (`2 / 69`).
