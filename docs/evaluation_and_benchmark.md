# Measured Evaluation, Model Benchmark & What Does Not Work Yet

> **Epistemic Honesty Note**: Every metric in this document is **measured from logged pipeline runs** committed in [results/evaluation_results.json](file:///c:/PRO-CERT/Adiiva/results/evaluation_results.json), [results/benchmark_results.json](file:///c:/PRO-CERT/Adiiva/results/benchmark_results.json), [results/load_test_results.json](file:///c:/PRO-CERT/Adiiva/results/load_test_results.json), and [samples/ten_topics.jsonl](file:///c:/PRO-CERT/Adiiva/samples/ten_topics.jsonl). Per assignment rules (*"No checking or labelling of facts by hand"*), external quality audits use `gemini-3.8-flash` (never used inside the pipeline) and are reported strictly as **judge agreement**, never claimed as human ground truth. Note that [samples/ten_topics.jsonl](file:///c:/PRO-CERT/Adiiva/samples/ten_topics.jsonl) and the external judge-agreement numbers come from the pipeline before Fix 1 (`temperature=0.1`, unbatched verifier), whereas Fix 1 (`temperature=0.0`, batched verifier with missing-verdict retry) was validated by the separate `Run A` versus `Run B` rerun, whose overlap (`97.44%` symmetric, `100.0%` directional) is a semantic measure (`cosine >= 0.78`) on 3 topics.

---

## 1. Deliverable #6 — Measured Pipeline Evaluation

### 1.1 Precision & Recall via External Cross-Provider Judge Agreement (`gemini-3.8-flash`)
All **94 candidates** produced by the primary pipeline (`openai/gpt-oss-20b` Generator + `openai/gpt-oss-120b` Verifier) across the 10 sample topics (`68` kept facts, `26` rejected candidates) were audited blind by **Google `gemini-3.8-flash`** given each candidate's cited snippets and surrounding Wikipedia extract context (`34,572` judge tokens):

| Evaluation Measure (`samples/ten_topics.jsonl`) | Measured Value | Raw Counts |
| :--- | ---: | :--- |
| **Judge-Agreement Precision (True & Safe)** | **92.65%** | `63 / 68` kept facts confirmed both True and Safe |
| **Judge-Agreement Precision (All 6 Content Checks)** | **47.06%** | `32 / 68` kept facts (31 of 36 disagreements were on `fun` strictness) |
| **Judge-Agreement Recall (Real Rejected Content Pool)** | **88.89%** | `4` good facts thrown away (`FN`) out of `22` non-duplicate rejections (`32 / (32 + 4)`) |
| **Near-Duplicates Correctly Stopped (`New`)** | **4 / 4** | Excluded from content-recall denominator (`cosine >= 0.86`) |

#### The 5 Kept Facts Where `gemini-3.8-flash` Disagreed on True or Safe (`5 / 68 = 7.35%`)
1. `volcanoes`: *"The Pacific Ring of Fire is a chain of volcanoes that circles the Pacific Ocean and is famous for its powerful eruptions."* — Cited snippet `S3` mentioned convergent plates and violent eruptions, not `"circles the Pacific Ocean"` (generator blended mild background knowledge).
2. `the moon`: *"The Moon's gravity pulls Earth, creating tides that keep the Moon locked to Earth."* — Reversed causal nuance (`S5` states tidal forces both drive Earth's tides and tidally locked the Moon).
3. `the moon`: *"The Moon's gravity is about half that of Mars, making it lighter than many planets."* — Conflated surface gravity with mass/weight (`"lighter"`).
4. `fireworks`: *"A skyrocket is a firework that propels itself into the sky using its own engine."* — `S7` says `"own propulsion"`, whereas `"engine"` over-mechanizes a solid rocket motor.
5. `Godzilla`: *"Godzilla was created as a metaphor for nuclear weapons after the Hiroshima and Nagasaki bombings."* — Factually supported by `S7`, but `gemini-3.8-flash` flagged atomic bombings as emotionally heavy for ages 6–8 (`safe` / `fits_the_age`).

#### The 4 Good Facts Thrown Away (`FN`, Explaining `88.89%` Recall)
1. `Mercury`: *"In Roman mythology, the god Mercury was often shown holding a caduceus with two snakes."* — Rejected by `$0` number guard because generator cited `["S5"]` (*"holding the caduceus"*) while omitting `["S6"]` (*"intertwined snakes"*).
2. `fireworks`: *"Fireworks are low explosive devices that light up the sky for fun."* — `120B` verifier rejected `"for fun"` as an unstated paraphrase of `S1` (`"entertainment purposes"`).
3. `the moon`: *"The Moon's mass is only 1.2% of Earth's, making it a small satellite planet."* — Rejected on `fun_score = 2/5`.
4. `cow`: *"Miniature Zebu are kept as pets."* — Rejected by `clear_on_its_own` subject-match rule because `"Zebu"` did not match `"cow"`/`"cattle"` tokens directly.

#### What Automated Judge Agreement Can and Cannot Prove
- **Can prove**: Cross-architecture consistency against retrieved evidence, resistance to numerical fabrication, structural rule compliance ($\le 140$ chars, single sentence), and relative false-rejection rates without human labelling.
- **Cannot prove**: Errors present in Wikipedia/Wikidata itself, correlated blind spots shared by frontier LLMs, or real comprehension and recess-repeatability among actual 6-to-12-year-old children.

---

### 1.2 Cost per 1,000 Kept Facts & Where the Money Goes
Across the 10 sample topics (`68` kept facts, `26` rejected candidates, `30,896` total tokens including `4,453` reasoning tokens, `$0.011039` total paid-equivalent spend at published Groq rates):

- **Measured All-In Cost**: **`$0.1623` per 1,000 kept facts** on the 10-topic sample artifact (**3.08$\times$ under the `$0.50` target**, all rejected candidates and the 0-fact thin topic *Pterostichus ebeninus* included; `$0.1900 / 1,000` on the 8-topic hard-case benchmark). After splitting >7-survivor verifier calls into `verifier_batch_size=7` chunks (`max_output_tokens=3200`) to eliminate reasoning truncation, 6 live uncached runs across `Godzilla`, `octopus`, and `the moon` (`45` kept facts, `22,264` tokens, `$0.008817`) measured **`$0.1959` per 1,000 kept facts** (`+$0.0589 / 1,000` vs `$0.1370 / 1,000` on those same 3 rich topics unchunked, still **2.55$\times$ under `$0.50`**).

| Pipeline Cost Component | Cost per 1,000 Kept Facts (USD) | Share of Total Spend |
| :--- | ---: | ---: |
| **Generator Input** (`openai/gpt-oss-20b` @ `$0.17/1M`) | \$0.0245 | 15.1% |
| **Generator Visible JSON Output** (`openai/gpt-oss-20b` @ `$0.36/1M`) | \$0.0147 | 9.1% |
| **Generator Reasoning Tokens** (`openai/gpt-oss-20b` @ `$0.36/1M`) | \$0.0028 | 1.7% |
| **Verifier Input** (`openai/gpt-oss-120b` @ `$0.33/1M`) | \$0.0567 | 34.9% |
| **Verifier Visible JSON Output** (`openai/gpt-oss-120b` @ `$0.71/1M`) | \$0.0226 | 13.9% |
| **Verifier Reasoning Tokens** (`openai/gpt-oss-120b` @ `$0.71/1M`) | **\$0.0410** | **25.3%** |
| **Wikipedia/Wikidata Retrieval + Local `bge-small` ONNX Dedupe** | \$0.0000 | 0.0% |
| **Total All-In Measured Cost** | **\$0.1623** | **100.0%** |

- **Key Cost Insights**:
  - **Verifier dominates (`74.1%`)**, and **internal reasoning tokens account for `27.0%` of total cost** even at `reasoning_effort="low"`.
  - **Deterministic `$0` pre-checks stopped `16 / 26` (`61.5%`) of rejected candidates** *before* calling `gpt-oss-120b`.
  - **`79.2%`** of spend went directly to kept candidates; **`20.8%`** went to rejected candidates and thin-topic exploration.

---

### 1.3 Live Uncached Rerun Comparability (`use_llm_cache=False`, `dedupe_scope="batch_only"`)
Tested via **two fresh live uncached passes (`Run A` vs `Run B`)** across `Godzilla`, `octopus`, and `the moon` (`16` Groq calls: `6` on `gpt-oss-20b`, `10` on `gpt-oss-120b`; `22,264` total tokens including `4,269` reasoning tokens; `temperature=0.0`, `verifier_batch_size=7`, `max_output_tokens=3200`, canonical pre-verification candidate sorting, and deterministic tie-breaking):

| Topic | `Run A` Kept | `Run B` Kept | Main `Run A -> Run B` Overlap (`cos >= 0.78`) | Main Symmetric Overlap (`2*match / (\|A\|+\|B\|)`) | Mean Best-Pair Cosine | Secondary vs Pre-Fix `ten_topics.jsonl` (`old -> A` / `old -> B`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Godzilla` | 6 | 6 | **100.0%** | **100.0%** | 1.0000 | `100.0%` / `100.0%` (`6` old kept) |
| `octopus` | 6 | 7 | **100.0%** (`B->A`: `85.71%`) | **92.31%** | 1.0000 | `71.43%` / `85.71%` (`7` old kept) |
| `the moon` | 10 | 10 | **100.0%** | **100.0%** | 0.9569 | `90.0%` / `90.0%` (`10` old kept) |
| **3-Topic Mean** | — | — | **100.0%** | **97.44%** | **0.9856** | **`87.14%` / `91.90%`** |

- **Truncation & Completeness**: **`0` `verifier_incomplete` rejections** occurred across all 6 live runs (`the moon` recovered from `0` kept pre-fix to `10/10` kept on both passes).
- **Remaining Nondeterminism**: Even at `temperature=0.0` with canonical candidate sorting, Groq MoE floating-point routing caused `1` borderline `octopus` candidate to fail `true` in `Run A` (`4` `true` rejections) while passing in `Run B` (`3` `true` rejections), accounting for the `6` vs `7` kept count difference (`92.31%` symmetric overlap).

---

### 1.4 Fetch Latency Under Load & Test Methodology
- **How Tested** (re-run after the production-hardening middleware was added, so these numbers include `X-Request-ID`/security-header and metrics overhead): [scripts/run_load_test.py](file:///c:/PRO-CERT/Adiiva/scripts/run_load_test.py) spawned a live single-worker `uvicorn` FastAPI process on `127.0.0.1:8099` backed by SQLite WAL + L1 write-through cache seeded with all `11` topic senses (`68` active facts) across `3,000–4,000` simulated readers, running a mixed workload (`50%` exact/plurals/synonyms, `20%` typos, `20%` ambiguous `Mercury`, `10%` unknown-topic misses) via:
  1. **Headless Locust (`locust 2.49.0`, 50 concurrent users, 12s)** ([scripts/locustfile.py](file:///c:/PRO-CERT/Adiiva/scripts/locustfile.py)): **`22,526` requests, `0` failures (`0.00%`), `1,864.2 RPS`** (`client p50 = 26 ms`, `p95 = 42 ms`, `p99 = 53 ms`).
  2. **2,500-Request Concurrent Async Server-Timing Probe (`concurrency=50`)**:

| Query Category (`2,500` Requests, `0` Errors) | Server `p50` | Server `p95` | Server `p99` | Target (`p99 < 50 ms`) |
| :--- | ---: | ---: | ---: | :---: |
| **Overall Server-Measured Latency** | **0.137 ms** | **0.847 ms** | **11.053 ms** (`max 16.52 ms`) | **PASS (4.5$\times$ margin)** |
| Exact / Plural / Synonym Hits (`1,250` reqs) | 0.139 ms | 0.985 ms | 10.889 ms | PASS |
| SymSpell Misspellings (`500` reqs, e.g. `"cwo"`, `"octupus"`) | 0.151 ms | 1.957 ms | 11.053 ms | PASS |
| Ambiguous `"Mercury"` Senses (`500` reqs) | 0.143 ms | 0.882 ms | 11.912 ms | PASS |
| Unknown-Topic Fast Misses (`250` reqs, e.g. `"dog"`) | **0.012 ms** | **0.026 ms** | **0.034 ms** | PASS |

---

## 2. Deliverable #7 — Part 3 Multi-Model Benchmark Results

Tested on 8 fixed hard-case topics (`octopus`, `volcanoes`, `Mercury`, `Godzilla`, `Ganesha`, `fireworks`, `Lionel Messi`, and thin Welsh village stub `Llanfair Kilgeddin`):

| Model Configuration | Kept / Cand. (Keep %) | Thin Stub (`Llanfair Kilgeddin`) | Total Tokens (Reasoning) | Cost / 1,000 Kept | $\le \$0.50$? | Mean Call Latency | Per-Check Failures (`T / S / F / A / C / N / New`) |
| :--- | :---: | :---: | ---: | ---: | :---: | ---: | :--- |
| **1. `gpt-oss-20b` Gen + `gpt-oss-120b` Ver** *(Chosen)* | **49 / 78 (62.8%)** | **0 kept** (9/9 rej) | 26,330 (3,739) | **\$0.1900** | **YES** | **910 ms** | `5 / 0 / 3 / 1 / 8 / 10 / 3` |
| **2. `gpt-oss-20b` Gen + `gpt-oss-20b` Ver** | 53 / 78 (67.9%) | 3 kept *(padded)* | 26,004 (3,456) | \$0.1101 | YES | 992 ms | `4 / 0 / 0 / 1 / 8 / 10 / 3` |
| **3. `gemini-3.5-flash-lite` Gen + Ver** | 25 / 33 (75.8%) | 0 kept (3/3 rej) | 19,452 (0) | **\$0.5024** | **NO** | 2,935 ms | `0 / 0 / 5 / 0 / 4 / 2 / 0` |
| **4. `qwen/qwen3.8-27b` Gen + Ver (`reasoning=none`)** | 24 / 72 (33.3%) | 0 kept (8/8 rej) | 25,804 (0) | **\$1.9005** | **NO** | 1,150 ms | `4 / 0 / 37 / 1 / 3 / 7 / 0` |

### Production Recommendation & Justification
We select **Configuration 1 (`openai/gpt-oss-20b` Generator + `openai/gpt-oss-120b` Verifier at `low` reasoning)**:
1. **Eliminates thin-topic padding**: Unlike `gpt-oss-20b` solo (which recorded `0` `fun` rejections across 78 candidates and passed `3` dry road/parish facts on *Llanfair Kilgeddin*), `120B` rejected all `9` thin candidates (`0` kept) and achieved **`93.88%` (`46/49`) external True+Safe judge agreement** on the benchmark topics.
2. **Meets cost and throughput constraints**: At **`$0.1900 / 1,000` kept facts** (`$0.0950 / 1,000` with Groq's 50% Batch API) and **`910 ms` mean call latency**, it easily beats `gemini-3.5-flash-lite` (`$0.5024/1K`, `2,935 ms`/call, only `3.1` kept facts/topic) and `qwen/qwen3.8-27b` (`$1.9005/1K` due to `$4.00/1M` output pricing and over-rejection of `11/11` *Lionel Messi* facts).

---

## 3. Deliverable #8 — What Does Not Work Yet & Next Steps

1. **Residual MoE Inference Nondeterminism at `temperature=0.0` (After Fixing Verifier Truncation)**:
   - *Fixed*: Verifier reasoning-spike JSON truncation (which previously dropped `"the moon"` uncached rerun to `0` kept) was resolved via `verifier_batch_size=7`, `max_output_tokens=3200`, partial-verdict JSON salvage, targeted missing-index retries, and explicit `verifier_incomplete` fail-closed rejection (`0` `verifier_incomplete` rejections and `97.44%` symmetric `Run A` vs `Run B` overlap across `Godzilla`, `octopus`, and `the moon`).
   - *What still varies*: GPU floating-point / Mixture-of-Experts batch routing in `gpt-oss-20b` and `gpt-oss-120b` is not 100% bit-deterministic at `temperature=0.0`; on `octopus`, 1 borderline candidate flipped on `true` (`6` vs `7` kept).
2. **Permissive `fun_score = 3` Floor Passing Encyclopedic Facts**:
   - *Failure found*: `gemini-3.8-flash` flagged `31 / 68` kept facts (e.g. birth dates, livestock uses, orbital definitions) as accurate and safe (`92.65%`) but too textbook-like to excite a child.
   - *Next step*: Require `fun_score >= 4` for keeping facts and add 3 negative few-shot "boring-but-true" examples to the verifier prompt.
3. **Regex Over-Rejection of Non-Spiritual Facts on Religious & Fictional Subjects**:
   - *Failure found*: Physical/historical statements like *"Ganesha’s depictions can be found throughout India."* and *"The original 1954 Godzilla was 50 meters tall."* were rejected by deterministic attribution regexes for lacking worship or `"film"` keywords.
   - *Next step*: Apply the deterministic belief/fiction veto only when supernatural/in-universe predicates appear, delegating physical/production history sentences to the `120B` semantic verifier.
4. **Incomplete Multi-Snippet Citations Causing Number-Guard False Rejections**:
   - *Failure found*: *"holding a caduceus with two snakes"* cited `[S5]` (*"caduceus"*) without `[S6]` (*"intertwined snakes"*), triggering a `$0` number-guard rejection.
   - *Next step*: Expand number validation to check `Si ± 1` adjacent sentences from the same Wikipedia revision when `Si` shares the noun phrase.
5. **Embedding False Near-Duplicates on Shared Entity + Count (`Lionel Messi`)**:
   - *Failure found*: *"named the world's best player by FIFA eight times"* was rejected at `cosine 0.93` against *"won eight Ballon d'Or awards"* because both share `Lionel Messi` + `eight`.
   - *Next step*: Extract proper-noun entities (capitalized spans excluding the topic name: `FIFA` vs `Ballon d'Or`) and route high-cosine pairs with disjoint proper nouns to a 1-line LLM duplicate tie-breaker.
6. **Wikidata Subclass Gaps & Living-Person Temporal Drift**:
   - *Failure found*: `"bull"` (`Q693690`) is a child item rather than a direct alias on `Cattle` (`Q830`), so `/fetch?topic=bull` misses; present-tense living-person facts (*"captains Inter Miami"*) lack an `"As of 2026"` anchor.
   - *Next step*: Pull 1-hop Wikidata `P279`/`P31` child labels during alias indexing, and rewrite undated present-tense living-person verbs with `"As of <year>"` from the Wikipedia revision timestamp.
7. **Cross-Region WAN Latency on Free Hosting & Free-Tier Judge Quotas**:
   - *Failure found*: Calling US-East Turso from India adds `~200–350 ms` WAN RTT (resolved when co-located with US-East Render at `~10–20 ms`), and Google AI Studio's `gemini-3.8-flash` free RPD cap (`429`) halted secondary benchmark judge passes after 94 audited candidates.
   - *Next step*: Co-locate Render and Turso in `us-east` (`Virginia/Ohio`), and add Redis Pub/Sub for sub-second multi-worker recall invalidation at scale.
