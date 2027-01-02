# 5-Minute Demo Video Script (Target Runtime: 4:35)

> **Recording Setup**: Split screen - **Terminal** on the left (`curl` / CLI), **Browser (`https://adiiva-verified-fun-facts.onrender.com` playground and `/docs`)** on the right. Before recording (off-screen), export `$env:ADMIN_API_KEY` in the shell so the value is never opened, typed, or echoed on screen.
>
> **The recall in section 3.4 can only be filmed once.** Recall is idempotent by design: a second `POST /facts/{id}/recall` returns the original tombstone with `already_recalled: true` and writes nothing new, and the fact stays gone from `/fetch`. So the "watch it disappear" moment exists exactly once per fact you choose. **Film section 3.4 last, in a single take.** If you need another take afterwards, say on camera that the fact was already recalled during the previous take and show `already_recalled: true` - that is still a correct demonstration of idempotence, just a different one.
>
> **Warm the service first.** Render Free sleeps after 15 idle minutes and takes roughly 20-60 seconds to wake. Hit `/healthz` once before recording, or keep an external 10-minute pinger running, so no clip opens with a hang.
>
> **Nothing is held back from recall any more.** An earlier build deliberately left a factually wrong cattle fact serving so it could be recalled on camera; three reviewers judged that indefensible and the regenerated catalogue no longer contains it. Section 3.4 now recalls a CORRECT fact and says so aloud.

---

## `[0:00 - 0:30]` 1. Goal & Two-Path Architecture (30s)
- **Say**: *"Hi, I'm presenting my verified fun-facts pipeline and catalogue for readers aged 6 to 12. Part 1 is an evidence-first generator and 7-check verifier using Groq's `gpt-oss-20b` and `gpt-oss-120b` at `$0.40` per 1,000 kept facts - imputed from published paid rates, since both runs were on free tiers that bill zero, and that is a mean: one topic, `cow`, costs `$2.97` per 1,000. Part 2 is a zero-LLM fetch service backed by an in-memory alias/SymSpell matcher, per-topic LRU cache, and durable Turso Cloud SQLite. In our 2,500-request probe at `381 RPS`, local server `p99` was `34.9 milliseconds`, but the client side of that same probe saw `p99` of `585 milliseconds`; our `1,412 RPS` Locust run measured only client latency (`p99` `95 milliseconds`), and `2,000 RPS` was not reached. Live on Render + Turso the server `p99` was `44.8 milliseconds` over only 30 requests."*
- **Show**: Flash the Mermaid diagram in [design_note.md](design_note.md).

---

## `[0:30 - 2:00]` 2. Part 1 Live: Topic Through Generate & Verify (90s)
- **Run in Terminal** (or via `POST /generate` in the live playground):
  ```powershell
  python -m scripts.generate_samples --topics "Mercury" "Pterostichus ebeninus" --output .cache/demo_run.jsonl --no-llm-cache
  ```
  (`--no-llm-cache` forces a real uncached run so the video shows live generation, about 15K tokens for these two topics on the Groq free tier; without the flag the answer is replayed from the disk cache.)
- **Show & Explain**:
  1. **Sense-split vs. thin-topic contrast**: `Mercury` splits via Wikipedia disambiguation into **3 senses** (`planet`, `element`, `mythology`), while obscure beetle `Pterostichus ebeninus` resolves to a 1-line Wikidata description and emits **`0` candidates** (`$0.00019` spent, zero padding).
  2. **Inspect one kept JSONL record & one rejected record**:
     ```powershell
     python -c "import json; lines=[json.loads(l) for l in open('samples/ten_topics.jsonl',encoding='utf-8')]; print(json.dumps(lines[0], indent=2)); print(json.dumps([x for x in lines if x['decision']=='rejected'][0], indent=2))"
     ```
  3. **Highlight**:

     → Section-scoped evidence quotes (`[Section Heading]`) with pinned Wikipedia `revid` inside `<untrusted_evidence_data>`.

     → All **7 check verdicts** (`true, safe, fun, fits_the_age, clear_on_its_own, neutral, new`), `min_age`, `safety_level`, `fun_score`, and `allocated_cost_per_kept_usd`.

     → Explicit failure reasons on rejected candidates (plus `over_topic_cap` when >10 candidates pass).

---

## `[2:00 - 3:45]` 3. Part 2 Live on Render + Turso: Match, Filter, Dedupe, Recall & Audit (105s)
- **Run against `https://adiiva-verified-fun-facts.onrender.com`**:
  1. **Synonym & Short-Word 1-Letter Typo Matching (`"cow"` and `"cwo"` -> `Cattle`)**:
     ```powershell
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=cow&reader_id=demo_kid_1&limit=2"
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=cwo&reader_id=demo_kid_1&limit=1"
     ```

     → Point out: `"cow"` and 1-letter typo `"cwo"` resolve to `Cattle`, facts return **best first** (`fun_score DESC`), **zero facts repeat** for `demo_kid_1` (atomic `INSERT OR IGNORE ... RETURNING` claim in Turso), and `server_latency_ms` stays under `50 ms`.
  1b. **Everyday Names & Irregular Plurals (optional, ~10s)**:
     ```powershell
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=bull&reader_id=demo_kid_1b&limit=1"
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=octopi&reader_id=demo_kid_1b&limit=1"
     ```

     → Point out: `"bull"` reaches `Cattle` through the seeded Wikidata alias set (it is an ordinary English word, so the common-word guard sends it straight past fuzzy matching - only an exact alias resolves it), and `"octopi"` reaches `Octopus` through the irregular-plural table (`match_strategy: "stemmed_alias"`), since at `0.714` similarity it sits below the `0.75` typo gate and no suffix rule derives it.
  2. **Ambiguous Name + Sense & Age/Strictness Filter (`"Mercury"`)**:
     ```powershell
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=Mercury&sense=planet&age_band=9-12&strictness=strict&reader_id=demo_kid_2"
     ```

     → Point out `ambiguous: true`, `available_senses: ["element", "mythology", "planet"]`, and sense-filtered planetary facts.
  3. **Non-Blocking Unknown-Topic Miss Path (`"dog"`, Zero LLM Calls)**:
     ```powershell
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=dog&reader_id=demo_kid_2"
     ```

     → Point out: Common-word guard prevents 3-letter `"dog"` from colliding with `"cow"`, recording demand in `topic_miss_queue` (`miss_recorded: true`) and returning `hit: false, miss_reason: "unknown_topic"` immediately without calling any LLM.
  4. **Public Fact Audit & Admin Recall (run on a local `:8010` Docker container in the recorded video so live Render stays at `44` active facts)**:

     → Pick any currently served fact, show its audit record, recall it live with a reason, then
       fetch the topic again with a fresh reader ID to prove it is gone:
     ```powershell
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=octopus&reader_id=demo_pick&limit=1"
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/facts/<FACT_ID>/audit"
     curl.exe -s -X POST "https://adiiva-verified-fun-facts.onrender.com/facts/<FACT_ID>/recall" -H "X-Admin-Key: $env:ADMIN_API_KEY" -H "Content-Type: application/json" -d "{\"reason\": \"demonstration of live recall\"}"
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/fetch?topic=octopus&reader_id=demo_after_recall&limit=5"
     curl.exe -s "https://adiiva-verified-fun-facts.onrender.com/facts/<FACT_ID>/audit"
     ```

     → **Say on camera that this fact is correct and is being recalled purely to demonstrate the
       mechanism.** An earlier build left a factually wrong cattle fact serving so it could be
       recalled here; the regenerated catalogue no longer contains it and nothing is held back.

     → Point out: the fact disappears from `/fetch` immediately, `/audit` shows `status: "recalled"`
       with the recorded reason persisted in Turso, repeating the call returns `already_recalled: true`,
       and any future ingest citing that recalled evidence is held (`409`).

---

## `[3:45 - 4:35]` 4. Benchmark, Evaluation & Honest Failure Modes (50s)
- **Show** [evaluation_and_benchmark.md](evaluation_and_benchmark.md):

  → **4-Model Benchmark**: `gpt-oss-20b` solo (`$0.1756/1K`, `94.20%` True+Safe, `43.48%` All-6) achieved statistically indistinguishable judge agreement vs the deployed `20b + 120b` hybrid (`$0.3109/1K`, `93.22%` True+Safe, `42.37%` All-6; Fisher `p = 1.0`) at `43.5%` lower cost, while `qwen/qwen3.8-27b` (`$1.6159/1K`) and `gemini-3.5-flash-lite` (`$0.6957/1K`) exceeded the `$0.50/1K` cap.

  → **Measured Evaluation**: `92.06%` (`58/63`) True+Safe and `42.86%` (`27/63`) All-6 external `gemini-3.8-flash` judge agreement on a **complete** audit, `64.29%` content recall, `100%` `Run A` vs `Run B` rerun overlap (`90.48%` vs shipped sample), and a `+12.9` point selectivity shift (kept `42.9%` vs rejected `30.0%`, Fisher `p = 0.176`, directional only and not statistically significant).

  → **What does not work yet**: Say plainly that the 1 Jan regeneration **missed both pre-agreed age targets** (`9` facts at `min_age<=6` vs `10`; `3 of 9` topics serving a six-year-old vs `6`) and was shipped only to remove five earlier-named defects; that `19` of `63` generated facts (`5` automated judge + `14` external human review) had to be recalled on the live service (`44` active facts served); that `strictness` is a no-op (`63/63` labelled `strict`); that `cow` yields `1` fact at `$2.97 / 1,000`; and that nothing inspects a requested topic for safety before generation.
