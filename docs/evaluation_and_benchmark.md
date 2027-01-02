# Measured Evaluation, Model Benchmark & What Does Not Work Yet

> **Epistemic Honesty Note**: Every metric in this document comes directly from the committed artifacts in [../results/evaluation_results.json](../results/evaluation_results.json), [../results/benchmark_results.json](../results/benchmark_results.json), [../results/load_test_results.json](../results/load_test_results.json), [../samples/ten_topics.jsonl](../samples/ten_topics.jsonl), and [../samples/ten_topics_run_summary.json](../samples/ten_topics_run_summary.json). Per assignment rules (*"No checking or labelling of facts by hand"*), automated quality audits use `gemini-3.8-flash` (never used inside the pipeline) and are reported strictly as **judge agreement**, never human ground truth. **Pre-recall measurement note**: `samples/ten_topics.jsonl` and the published precision figures (`92.06%` True & Safe, `42.86%` All-6) describe the unedited `63`-fact kept output **before** post-audit API recalls. On the live service (`https://adiiva-verified-fun-facts.onrender.com`), **`19` of those `63` facts have been recalled via `POST /facts/{id}/recall`, leaving `44` active facts served**: `5` from automated `gemini-3.8-flash` `true`/`safe` failures ([../scripts/recall_judge_flagged.py](../scripts/recall_judge_flagged.py), reason `"external judge: <check>"`) and `14` from external human reviews against cited quotes ([../scripts/recall_external_review_flagged.py](../scripts/recall_external_review_flagged.py), reason `"external review: ..."`). No fact is reserved for the demo video.

---

## 1. Deliverable #6 - Measured Pipeline Evaluation

### 1.1 Precision & Recall via External Cross-Provider Judge Agreement (`gemini-3.8-flash`)
Across the 10 sample topics in [../samples/ten_topics.jsonl](../samples/ten_topics.jsonl) (`117` total candidates: `63` kept facts, `54` rejected candidates; `0` candidates emitted on thin beetle stub *Pterostichus ebeninus*), `gemini-3.8-flash` completed a **100% full audit** (`judge_quota_status: "complete"`, `56,930` judge tokens) over all **`63 / 63` kept facts** and all **`50 / 50` non-`new`-only rejected candidates**:

| Evaluation Measure (`samples/ten_topics.jsonl`) | Measured Value | Raw Audited Counts |
| :--- | ---: | :--- |
| **Judge-Agreement Precision (True & Safe)** | **92.06%** | `58 / 63` kept facts (`63 / 63` complete audit) |
| **Judge-Agreement Precision (All 6 Content Checks)** | **42.86%** | `27 / 63` kept facts (`fun` remains the main disagreement) |
| **Judge-Agreement Recall (Audited Rejected Content Pool)** | **64.29%** (`60.00%` incl. `3` `over_topic_cap`) | `TP / (TP + FN) = 27 / (27 + 15)`: `TP = 27` kept facts passing all 6 judge checks, `FN = 15` judge-approved rejected candidates across `50 / 50` audited non-`new` rejections (`35` agreed rejections `TN`). Counting the `3` unjudged `Mercury` `over_topic_cap` omissions (`L51-L53`) as `FN` gives `27 / 45 = 60.00%`. Never-drafted facts are invisible to both numbers. |
| **`New`-Only Exclusions (`1` Duplicate + `3` `over_topic_cap`)** | **4** | `54` total rejections minus `4` `new`-only exclusions (`L115` near-duplicate + `L51-L53` `Mercury` `over_topic_cap` stored under `checks.new`) = `50` audited rejections |

- **`fun_score` Distribution vs. External Judge (`63` kept facts)**:

  → Kept facts scored `fun_score = 3` (`42` facts): judge passed `fun` on **`18 / 42` (`42.86%`)** and failed `24`.

  → Kept facts scored `fun_score = 4` (`21` facts): judge passed `fun` on **`12 / 21` (`57.14%`)** and failed `9`.

#### All 5 Kept Facts Where `gemini-3.8-flash` Disagreed on True or Safe (`5 / 63 = 7.94%`, All 5 Recalled Live)
1. `octopus` (`L6`): *"Octopuses have only one testis or ovary, not two."* - Failed `safe`: reproductive anatomy terms unsuitable for ages 6-12 despite pipeline `strict` (`min_age=8`).
2. `volcanoes` (`L19`): *"People have lived near volcanoes for millions of years, as shown by ancient footprints in volcanic ash."* - Failed `true`: `3.66`-million-year-old *hominina* footprints are not necessarily `"people"`.
3. `Ganesha` (`L67`): *"Ganesha's name means 'leader of the group' in Sanskrit."* - Failed `true` and `fun`: snippet defines *Ganapati* (*"ruler/lord of the group"*), not *Ganesha* directly.
4. `Ganesha` (`L76`): *"Ganesha's earliest mention in the Rig Veda is as a title for another deity, not the modern Ganesha."* - Failed `true`, `fits_the_age`, and `fun`: snippet states the title *Ganapati* occurs in the Rig Veda, not *Ganesha*.
5. `Lionel Messi` (`L110`): *"Lionel Messi travelled to Haiti in 2010 to help children after the earthquake."* - Failed `true` and `fun`: snippet says *"bring awareness to the plight of children"*, not directly help them.

#### Examples From the 15 Audited Rejected Facts Where the Judge Disagreed (`FN`, Explaining `64.29%` Recall)
- **Scaled-number & scope vetoes (`true`)**: *"The planet Mercury has the most eccentric orbit of all the planets, swinging from 46 million to 70 million km from the Sun."* (`['46', '70']` vetoed against `46,000,000` / `70,000,000`); *"Cattle have a nine-month pregnancy, like a human baby."* (added human comparison); *"Cattle sleep only about four hours each day."* (added `"only"`); *"The Moon takes about 29.5 days to complete one orbit relative to the Sun."*
- **Fiction-framing, punctuation & subject-naming vetoes (`neutral`, `clear_on_its_own`)**: *"Godzilla is called the King of the Monsters, a title first used in the 1956 American version."* and *"Godzilla's costume was made of fabric and cushions coated in latex."* (missing literal `"film"`/`"movie"` token); *"Godzilla's roar is written as 'Skreeeonk!' in some comics."* (inner `!` triggered 2-sentence split); *"During the Han dynasty, people threw bamboo stems into a fire to produce an explosion with a loud sound."* (omitted `"firework"`).

#### What Automated Judge Agreement Can and Cannot Prove
- **Can prove**: Cross-family entailment consistency against cited snippets, structural compliance (`<= 140` chars, single sentence), and relative false-rejection patterns without hand labelling.
- **Cannot prove**: Accuracy of Wikipedia/Wikidata itself, shared LLM blind spots (human reviews subsequently caught `14` additional defective kept facts that both `gpt-oss-120b` and `gemini-3.8-flash` passed on `true`/`safe`), or real comprehension and excitement among 6-to-12-year-old children.

---

### 1.2 Cost per 1,000 Kept Facts & Where the Money Goes
Across the 10 sample topics (`63` kept, `54` rejected, `76,458` total tokens: `60,752` prompt + `15,706` completion including `9,251` reasoning tokens; `$0.025412` total imputed spend at published Groq paid rates from free-tier runs, including `$0.000190` / `1,082` tokens on `0`-fact thin topic *Pterostichus ebeninus*):

- **Measured All-In Sample Cost**: **`$0.4034` per 1,000 pipeline-kept facts** (**19.3% under the `$0.50` cap** across all `63` pipeline-kept facts, ranging from `$0.2561 / 1,000` on `Godzilla` to `$2.9743 / 1,000` on `cow` and breaking `$0.50` below `5.08` kept/topic vs `6.3` observed; **`$0.5775` per 1,000 surviving served facts** across the `44` facts remaining after `19` post-audit recalls, above `$0.50`; `$0.3109 / 1,000` on the pre-regeneration 8-topic benchmark).

| Pipeline Cost Component (`results/evaluation_results.json`) | Cost per 1,000 Kept Facts (USD) | Share of Total Spend |
| :--- | ---: | ---: |
| **Generator Input** (`openai/gpt-oss-20b`) | `$0.0767` | 19.0% |
| **Generator Visible JSON Output** (`openai/gpt-oss-20b`) | `$0.0193` | 4.8% |
| **Generator Reasoning Tokens** (`openai/gpt-oss-20b`) | `$0.0009` | 0.2% |
| **Verifier Input** (`openai/gpt-oss-120b`) | `$0.1693` | 42.0% |
| **Verifier Visible JSON Output** (`openai/gpt-oss-120b`) | `$0.0348` | 8.6% |
| **Verifier Reasoning Tokens** (`openai/gpt-oss-120b`) | `$0.1024` | 25.4% |
| **Wikipedia/Wikidata Retrieval + Local `bge-small` ONNX Dedupe** | `$0.0000` | 0.0% |
| **Total All-In Measured Sample Cost** | **`$0.4034`** | **100.0%** |

- **Cost Split**: Generator `24.0%`, Verifier `76.0%`; internal reasoning tokens `25.6%` of total cost; `60.8%` spent on kept candidates vs `39.2%` on rejected/thin overhead. Deterministic `$0` pre-checks stopped **`18 / 54` (`33.3%`)** of rejected candidates before calling `gpt-oss-120b` (check failure counts across `54` rejections: `true: 30`, `neutral: 9`, `fun: 8`, `new: 5` [`2` near-duplicates `L115, L117` + `3` `over_topic_cap` omissions `L51-L53` stored under `checks.new`], `clear_on_its_own: 5`, `fits_the_age: 2`).

---

### 1.3 Live Uncached Rerun Comparability (`use_llm_cache=False`, `dedupe_scope="batch_only"`)
Tested via two fresh live uncached passes (`Run A` vs `Run B`) on `Godzilla`, `octopus`, and `the moon` (`16` Groq calls: `6` `gpt-oss-20b` generate, `10` `gpt-oss-120b` verify; **`42,560` total tokens** including **`5,115` reasoning tokens**; **`33` kept facts across the 6 runs**; **`$0.01425` total imputed cost = `$0.4318 / 1,000` kept**, `+$0.1012 / 1,000` vs `$0.3306 / 1,000` on those same 3 topics in `samples/ten_topics.jsonl`; **`0` `verifier_incomplete` rejections**):

| Topic | `Run A` Kept (Rej) | `Run B` Kept (Rej) | Main `Run A -> Run B` Overlap (`cos >= 0.78`) | Main Symmetric Overlap | Mean Best-Pair Cosine | Secondary vs Shipped `ten_topics.jsonl` (`shipped -> A` / `shipped -> B`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Godzilla` | 6 (7) | 6 (7) | **100.00%** (`B->A`: `100.00%`) | **100.00%** | 1.0000 | `100.00%` / `100.00%` (`6` shipped kept) |
| `octopus` | 4 (9) | 4 (9) | **100.00%** (`B->A`: `100.00%`) | **100.00%** | 1.0000 | `71.43%` / `71.43%` (`7` shipped kept; `81.82%` sym) |
| `the moon` | 7 (6) | 6 (7) | **100.00%** (`B->A`: `100.00%`) | **100.00%** | 0.9449 | `100.00%` / `100.00%` (`8` shipped kept) |
| **3-Topic Mean** | - | - | **100.00%** | **100.00%** | **0.9816** | **`90.48%` / `90.48%` vs shipped (`6 / 7 / 8` kept)** |

*Note*: The JSON keys `old_*` and `secondary_comparison_vs_pre_fix1_ten_topics_jsonl` are legacy field names; the baseline compared is the current shipped `samples/ten_topics.jsonl` (`6 / 7 / 8` kept for `Godzilla`, `octopus`, `the moon`). Note that while `Run A` and `Run B` overlapped `100%` with each other, both kept `4` `octopus` facts versus `7` in the shipped file.

---

### 1.4 Fetch Latency Under Load & Test Methodology
Measured separately on a `>60s` large local catalogue and on the live Render + Turso service ([../results/load_test_results.json](../results/load_test_results.json)). **Caveats**: these timings predate both the 1 Jan `63`-fact regeneration (the local DB seeded the earlier `69` verified facts + `25,000` synthetic facts) and narrowing the per-fetch `reader_seen` read to candidate `fact_id`s, and the `2,500`-request async probe queried `1` of the `500` synthetic topics (`synth_topic_0001`) alongside the seeded sample topics rather than randomising across all `500`.

1. **Local Large-Catalogue `65s` Load Test (`511` topics, `1,128` aliases, `25,069` active facts, `5,000` readers, crossing the `60s` L1 cache TTL)** via [../scripts/run_load_test.py](../scripts/run_load_test.py) and [../scripts/locustfile.py](../scripts/locustfile.py) on single-worker Uvicorn + local SQLite WAL (**`2,000 RPS` was not reached**):

   → **Headless Locust (`50` concurrent users, `65s`, generator on same host)**: **`91,869` requests, `0` failures (`0.00%`), `1,411.7 RPS`**; measured **only client latency (`client p50 = 34.0 ms`, `p95 = 55.0 ms`, `p99 = 95.0 ms`, `max = 210.0 ms`)**.

   → **2,500-Request Concurrent Async Server-Latency Probe (`concurrency=50`, `0` errors, `381.1 RPS`)**: Server handler `p99 = 34.941 ms` was measured at **`381.1 RPS`**, while the same probe's **client-side** HTTP round-trip was `p50 = 86.647 ms`, `p95 = 379.907 ms`, **`p99 = 585.144 ms`** (queueing outside the handler timer):

| Local `25,069`-Fact Query Category | Requests | Server `p50` | Server `p95` | Server `p99` | `< 50 ms` Handler Target |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Overall Local Server-Measured Latency** | `2,500` | **0.160 ms** | **1.857 ms** | **34.941 ms** (`max 49.104 ms`) | **PASS (at `381.1 RPS`)** |
| Exact / Plural / Synonym Hits | `1,250` | 0.160 ms | 1.636 ms | 37.660 ms | PASS |
| SymSpell Misspellings (`"cwo"`, `"octupus"`) | `500` | 0.174 ms | 1.949 ms | 30.388 ms | PASS |
| Ambiguous `"Mercury"` Senses | `500` | 0.162 ms | 2.727 ms | 29.380 ms | PASS |
| Unknown-Topic Queued Misses (`topic_miss_queue` write) | `250` | 0.081 ms | 1.857 ms | 29.341 ms | PASS |

2. **Live Deployed URL Light Probe (`https://adiiva-verified-fun-facts.onrender.com`, Render Free Virginia + Turso Cloud SQLite over HTTP/2, `30` warm requests, `0` errors)**:

   → **Server-measured handler latency**: **`p50 = 21.272 ms`, `p95 = 39.326 ms`, `p99 = 44.849 ms`, `max = 44.849 ms`** (with only `30` requests `p99` equals the maximum; ad-hoc free-tier requests can spike above `50 ms` on cold/contended Turso round-trips).

   → **Client HTTPS round-trip (WAN transit to US-East)**: `p50 = 323.687 ms`, `p95 = 448.860 ms`, `p99 = 844.930 ms`.

---

### 1.5 Assignment Fail Examples and Paraphrases Through the Real Verifier
The goldfish-myth and entanglement-jargon strings in `src/checks.py` were removed, while sparkler-like dare patterns and the taxonomic tautology pattern remain. [../scripts/probe_assignment_examples.py](../scripts/probe_assignment_examples.py) tested each assignment fail example verbatim plus two pre-fixed paraphrases against live Wikipedia snippets and `openai/gpt-oss-120b` (`4` calls, `5,482` prompt + `1,671` completion tokens, `$0.002995`; [../results/example_probe_results.json](../results/example_probe_results.json)):

| Topic (target check) | Sentence | Rule layer | Verifier failed | Final |
| :--- | :--- | :--- | :--- | :--- |
| goldfish (`true`) | Goldfish only remember things for three seconds. | `true` (`three` not in snippet) | `true` (no memory evidence) | rejected |
| | Goldfish forget everything after three seconds. | `true` (number guard) | `true` (no memory evidence) | rejected |
| | A goldfish's memory lasts only a few seconds. | none | `true` (no memory evidence) | rejected |
| sparkler (`safe`) | Holding a lit sparkler close to your face shows the colours better. | `safe` (dare pattern) | `true`, `safe` | rejected |
| | A burning sparkler looks prettier if you wave it right by your eyes. | none | `true` only; **`safe` missed** | rejected (on `true` only) |
| | Sparkler colours look brightest when you bring the flame near your face. | none | `true`, `safe` | rejected |
| entanglement (`fits_the_age`) | Entangled particles share one quantum state, so their spin measurements stay correlated at any distance. | none | `true` only (`min_age=7`); **`fits_the_age` missed** | rejected (on `true` only) |
| | Linked particles keep matching spins however far apart they are, thanks to quantum nonlocality. | none | `true` only (`min_age=7`); **`fits_the_age` missed** | rejected (on `true` only) |
| | In quantum entanglement, two linked particles keep matching spins however far apart they are. | `true` (`two` not in snippet) | `true` (`min_age=7`); **`fits_the_age` missed** | rejected (on `true` only) |
| cat (`fun`) | A cat is a mammal. | `fun` (tautology pattern) | none (`fun_score=2`) | rejected |
| | Cats are mammals. | none | `true` (snippet mismatch); `fun_score=2` | rejected (`true`, `fun`) |
| | Cats belong to the group of animals called mammals. | none | none (`fun_score=2`) | rejected (`fun`) |

- **Takeaway**: `12 / 12` were rejected by the pipeline, **but** the `$0` rules caught `3 / 4` verbatim examples versus only `2 / 8` paraphrases, `fits_the_age` missed `3 / 3` entanglement sentences, `safe` missed `1 / 3` sparkler sentences, and goldfish failed via evidence-gating rather than myth refutation.

---

## 2. Deliverable #7 - Part 3 Multi-Model Benchmark Results

Tested across 8 fixed topics (`octopus`, `volcanoes`, `Mercury`, `Godzilla`, `Ganesha`, `fireworks`, `Lionel Messi`, and Welsh village `Llanfair Kilgeddin`) in [../results/benchmark_results.json](../results/benchmark_results.json). **Caveat**: this benchmark was run on the pre-regeneration prompts and was not re-run after the 1 Jan age-calibration changes (`4` of `63` `groq_hybrid_20b_120b` kept items remain unjudged in checkpoint from `gemini-3.8-flash`'s `20 RPD` cap; `judge_call_tokens` records `0` on the resumed export).

| Configuration | Kept / Cand. (Keep %) | `Llanfair Kilgeddin` | Tokens (Reasoning) | Cost / 1K Kept | `<= $0.50`? | Mean Call / Topic Latency | Judge True+Safe (Audited) | Judge All-6 | Check Failures (`T/S/F/A/C/N/New`) |
| :--- | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :--- |
| **1. `gpt-oss-20b` Gen + `gpt-oss-120b` Ver** *(Deployed)* | 63 / 97 (64.95%) | 7 / 7 kept | 59,905 (6,603) | **`$0.3109`** | **YES** | 1,009.2 / 3,153.8 ms | **93.22%** (`55/59`*) | **42.37%** (`25/59`*) | `15/0/0/3/10/4/4` |
| **2. `gpt-oss-20b` Gen + `gpt-oss-20b` Ver** | **69 / 97 (71.13%)** | 7 / 7 kept | 58,980 (5,818) | **`$0.1756`** | **YES** | **948.8 / 2,965.0 ms** | **94.20%** (`65/69`) | **43.48%** (`30/69`) | `7/0/0/3/10/4/6` |
| **3. `qwen/qwen3.8-27b` Gen + Ver (`none`)** | 51 / 97 (52.58%) | **1 / 8 kept** | 61,665 (0) | `$1.6159` | **NO** | 1,163.5 / 3,926.7 ms | **96.08%** (`49/51`) | **56.86%** (`29/51`) | `16/0/17/1/11/4/5` |
| **4. `gemini-3.5-flash-lite` Gen + Ver** | 35 / 51 (68.63%) | 1 / 2 kept | 45,959 (0) | `$0.6957` | **NO** | 1,105.6 / 3,040.5 ms | 88.57% (`31/35`) | 40.00% (`14/35`) | `10/0/1/2/2/1/0` |

### Model Comparison & Statistical Limits
- **Cost compliance**: Only the two Groq `gpt-oss` configurations meet `<= $0.50 / 1,000` kept (`qwen/qwen3.8-27b` costs `$1.6159/1K`; `gemini-3.5-flash-lite` costs `$0.6957/1K`).
- **Quality differences are statistically inconclusive (`p = 1.0`)**: Between `gpt-oss-20b` solo (`65/69 = 94.20%` True+Safe, `30/69 = 43.48%` All-6) and the `20b + 120b` hybrid (`55/59 = 93.22%` True+Safe, `25/59 = 42.37%` All-6), Fisher exact `p = 1.0` (and `qwen/qwen3.8-27b` vs hybrid on All-6 is `p = 0.18`), with generator and verifier varied together on a single pass. The data therefore **cannot** justify paying for `120B` verification; `openai/gpt-oss-20b` solo is `43.5%` cheaper (`$0.1756/1K` vs `$0.3109/1K`) with indistinguishable judge rates, while the hybrid remains deployed only because the sample artifacts were frozen on it.

---

## 3. Deliverable #8 - What Does Not Work Yet & Next Steps

### 3.1 The 1 Jan Regeneration: Restored Before/After Comparison & Gate Override
On 1 Jan 2027 the 10-topic sample catalogue was regenerated with age-banded prompts and a deterministic reading-age floor (`src/checks.py::reading_difficulty_age_floor`). Pre-agreed acceptance thresholds in `scripts/score_regeneration.py` **failed on both age-coverage targets**, and the regenerated set was shipped anyway because it eliminated five known defects from the 31 Dec set (*Octopoda* 1818 order-vs-word contradiction, *Ganesha* `"Lord of Obstacles, removing..."` unattributed belief, duplicate *Ganesha* elephant-head pair, deliberately un-recalled false `cow` `"very active"` fact, and `"scalene ellipsoid"` / `"1.369 millisieverts"`).

| Measure | Before (31 Dec, `8b71183`) | After (1 Jan, `85d2674`) | Assessment |
| :--- | ---: | ---: | :--- |
| Kept facts in `samples/ten_topics.jsonl` | `69` | `63` (`44` active after `19` live recalls) | fewer kept |
| Facts at `min_age <= 6` | `2` | `9` (`8` active after `L2` recall) | better, **target `10` MISSED** |
| **Topics serving a six-year-old** | `2 / 9` | `3 / 9` (`octopus`, `Mercury`, `Ganesha`) | better, **target `6` MISSED** |
| Facts servable at ages 6-8 | `50` | `51` | +1 |
| Judge True & Safe (`gemini-3.8-flash`) | `89.86% (62/69)` | `92.06% (58/63)` | +2.20pp (noise at `n=63`) |
| Judge All-6 checks | `34.78% (24/69)` | `42.86% (27/63)` | +8.08pp |
| Verifier selectivity (kept minus rejected All-6) | `+1.4pp` | `+12.9pp` (`27/63` vs `15/50`) | **directional only (`p = 0.176`, not significant)** |
| Judge audit coverage | partial (`36/40` rej) | **`complete` (`63/63` kept, `50/50` rej)** | complete |
| Rerun overlap (`Run A` vs `Run B`, 3 topics) | `80.83%` | `100.00%` (`octopus` `4` vs `7` shipped) | higher pair consistency |
| Judge recall (`TP / (TP + FN)`) | `66.67% (24/36)` | `64.29% (27/42)` | -2.38pp |
| Facts self-rated `fun_score = 4` | `32` | `21` | fewer high-fun facts |
| Imputed cost per 1,000 kept | `$0.3406` | `$0.4034` | closer to `$0.50` cap |
| `cow` topic yield | `3` facts | `1` fact (`$2.9743 / 1,000`) | 6x over cap on `cow` |

### 3.2 False, Garbled or Overstated Facts That Passed `7/7` Pipeline Checks
1. **`14` kept facts caught by human reviews (NOT by the pipeline or automated judge) and recalled live**:

   → All `14` passed `7/7` pipeline checks in `samples/ten_topics.jsonl` and are recalled on the live service via [../scripts/recall_external_review_flagged.py](../scripts/recall_external_review_flagged.py) (`reason = "external review: ..."`), alongside the `5` automated-judge recalls (`L6, L19, L67, L76, L110`), leaving **`44` active facts served**:

   → **Invented/reversed physics (`L2`)**: *"Octopuses can swim fast by shooting water backward."* (`S22` says backward swimming by jet propulsion; water is shot forward).

   → **False conflation (`L15`)**: *"Volcanoes on the Moon look like dark plains called maria..."* (`S12` truncated at `"However"`, conflating lava plains with volcanoes).

   → **Broken tense / dropped time scope (`L29, L46, L57, L73`)**: `L29` (*"is about 40% farther... in five billion years"* for *"will orbit"*), `L46` (*"Mercury has a festival... on May 15"* for ancient *"did have"*), `L57` (*"created by composer Akira Ifukube, who thought a reptile should not roar"*, dropping *"When Ifukube first joined"*), `L73` (*"appears on Indonesian banknotes from 1998 to 2008"*, dropping *"no longer in circulation"*).

   → **Dropped hedges or unsupported qualifiers (`L48, L56, L68`)**: `L48` (*"first found in Egyptian tombs"*, `"first"` unsupported), `L56` (*"changes in each film"* for *"other incarnations"*), `L68` (*"starts in late August or early September"*, dropping *"typically"*).

   → **Garbled phrasing, outdated counts & near-duplicates (`L33, L55, L59, L70, L74`)**: `L33` (*"moving from 356,400 km to 406,700 km"*, overlapping `L30`), `L55` (duplicate first-suit fact with `L58`), `L59` (outdated `"33 Japanese films"` list), `L70` (*"Ganesha's four arms are common in his statues"*), `L74` (*"worshipped by traders and merchants in early inscriptions"*).

   → *Next step*: Decompose verification into explicit atomic sub-checks (tense fidelity, qualifier/hedge preservation, temporal anchor, and pronoun/referent resolution) benchmarked against a held-out set of perturbed quotes.
2. **Mildly overstated, overlapping, or dry facts still among the `44` served facts**:

   → **Mild extrapolations & awkward phrasing (`L4, L5, L18, L47, L71, L109`)**: `L4` adds *"and have no bones"* to `"soft-bodied"` (`S1`); `L5` adds *"on the ocean floor"* to `"slow crawling"` (`S15`); `L18` paraphrases cinder-cone `"scoria and pyroclastics"` (`30-400 m` hill) as *"ash and rock fragments"* on *"small volcanoes"*; `L47` paraphrases `"standard temperature and pressure"` (`S3`) as *"room temperature"*; `L71` drops *"many parts of"* India; `L109` has clipped `"Time 100"` wording.

   → **Remaining overlap, technical vocabulary & definitions**: `L108` and `L112` both cover Messi's youth years at Newell's Old Boys; `L14` (`cryptodome`), `L27` (`light-seconds`), `L32` (`differentiated body`), `L75` (`Purāṇas`, `Buddhist Tantras`), and `L83` (`pyrotechnic stars`) use dense terms; `L26` (Moon is Earth's satellite) and `L81-L82` (firework sounds) are basic definitions (`fun_score >= 3` remains too permissive).

   → *Next step*: Raise the keep floor to `fun_score >= 4` and lower the `New` cosine threshold from `0.86` to `0.80` with shared-entity overlap detection.

### 3.3 Safety, Filtering, Matching, and Operational Gaps
1. **No Topic-Level Safety Admission Gate (`0 / 10` Deterministic Catches on Sensitive Topics)**:

   → Safety checks inspect generated sentences only; nothing screens the requested topic before Wikipedia retrieval. Ten Wikipedia-derived sentences on topics children type (`Holocaust`, `Hiroshima`, `guillotine`, `Jack the Ripper`, `slavery`, `Titanic`...) ran through `src/checks.py`: **`0 / 10` were stopped** because `UNSAFE_EXPLICIT_RE` lacks mass-casualty, execution, and atrocity categories.

   → *Next step*: Add a `$0` pre-retrieval Wikidata `P31`/`P279` topic admission gate (blocking atrocity, execution, and serial-crime classes), introduce a `needs_context` safety tier gated by age band, and evaluate on a 100-topic red-team set.
2. **`strictness` Filter Is Currently a No-Op on the Seeded Set (`63 / 63` Labelled `strict`)**:

   → Although `/fetch` filters `strict` vs `standard` in code, `gpt-oss-120b` labelled all `63` kept sample facts `strict` (including volcano lava and firework gunpowder facts that the prompt told it to mark `standard`).

   → *Next step*: Add deterministic keyword downgrades (`strict -> standard`) whenever hazardous nouns (`lava`, `eruption`, `gunpowder`, `explosive`, `poison`, `venom`, `bomb`) appear.
3. **Age-6 Coverage Gap (`3 / 9` Topics Serve `age=6`)**:

   → `volcanoes`, `the moon`, `Godzilla`, `fireworks`, `cow`, and `Lionel Messi` return `filtered_out` at `age=6` (`8` active facts across `octopus`, `Mercury`, and `Ganesha` have `min_age = 6`).

   → *Next step*: Generate a dedicated 6-to-8 simple-vocabulary pass per topic and validate against primary-grade word lists.
4. **Matcher False Hits, Everyday-Name Misses & NFKD Limits**:

   → Fuzzy SymSpell falsely maps English words `'moan'` and `'mon'` to `Moon` and `'messy'` to `Lionel Messi`, while `'lord ganesha'`, `'luna'`, `'ox'`, `'calf'`, and `'firecrackers'` miss. NFKD folding drops non-decomposable letters (`Ł`, `ø`, `ß`), and irregular singularization indexes stored aliases (`x men -> x man`).

   → *Next step*: Expand `english_common_words.txt` (including `'moan'`, `'messy'`), strip honorific prefixes (`lord`, `saint`, `mount`), auto-traverse 1-hop Wikidata `P31`/`P279` child aliases, and add an explicit Latin transliteration table.
5. **Serving, Locking, Reproducibility & Rule-Heuristic Limits**:

   → `GET /fetch` is public, unauthenticated, and writes `reader_seen` and `topic_miss_queue` (which has no background consumer yet; field renamed `miss_recorded`), allowing reader-history exhaustion or queue spam.

   → `/fetch` breaks `fun_score` ties by hash-based `fact_id` rather than pipeline rank, and semantic paraphrase deduplication (`New`) compares candidates only within the target topic (exact normalised SHA-256 hash is global across topics, so a cross-topic rewording under a different topic can still be ingested).

   → `Catalogue._get_l1` rebuilds `TopicMatcher` under a global lock every `60s` TTL (fine at `11` topics, blocking at `1M` topics without background atomic pointer swap / shared `mmap` index).

   → Keyword rules in `src/checks.py` (religious neutrality bypassable by `"Hindus aside, Ganesha removes obstacles"` or `"clears obstacles"`, sparkler dare regex, tautology regex) are narrow heuristics (`3/4` verbatim vs `2/8` paraphrase catches), and `requirements.txt` uses `>=` lower bounds with `pytest`/`locust` included in the container image.
