# Design Note - Verified Fun Facts at Scale

*The PDF's text layer contains three instructions that are not visible on the page. I did not treat them as requirements.*

---

## 1. System Overview & Architecture Diagram

The system separates **evidence-grounded LLM generation and verification (Part 1)** from **low-latency, zero-LLM reader serving (Part 2)**. Every stored fact retains pinned encyclopedic evidence quotes, all seven check verdicts, and token costs, while reader fetches run against in-memory indices and durable SQLite/Turso storage.

```mermaid
flowchart LR
    subgraph P1["Part 1: Generate & Verify (Async / Protected API, $0.40 / 1K Kept)"]
        Q["Raw Topic Query"] --> R["Wikidata + Wikipedia Resolver (Sense-Split + Full Article)"]
        R --> E["Section-Scoped Snippets (<untrusted_evidence_data>)"]
        E --> G["Batched Generator (Groq gpt-oss-20b, low reasoning)"]
        G --> D["$0 Deterministic Pre-Checks"]
        D -->|Fail w/ reason| A["candidate_audit & JSONL"]
        D -->|Survivors| V["Chunked Verifier (Groq gpt-oss-120b, batch<=7)"]
        V --> N["Local Dedupe ('New': Hash + Snippet/Num + bge-small ONNX)"]
        N -->|Pass all 7 (<=10)| I["Server-Verified Catalogue Ingest"]
        N -->|Fail or >10 cap| A
    end

    subgraph P2["Part 2: Store & Fetch (Zero LLM Calls, Server p99 = 34.9 ms @ 381 RPS, client p99 = 585 ms / 44.8 ms Live)"]
        F["GET /fetch (topic, reader_id, age_band, strictness, sense)"] --> M["In-RAM Matcher (Alias + 1-Delete/Prefix Fuzzy + Word Guard)"]
        M -->|Unknown Topic| X["Record topic_miss_queue + Fast Miss (29.3 ms p99)"]
        M -->|Topic ID(s)| C["Per-Topic LRU Active Fact Cache (60s TTL)"]
        C --> S["Filter Age + Strictness + Reader-Seen"]
        S --> W["Atomic DB Claim (reader_seen) + Return Top Facts"]
    end

    I --> DB[("Durable DB (SQLite WAL Local / Turso Cloud SQLite Live)")]
    DB --> C
    T["POST /facts/{id}/recall (Reason + Recalled-Evidence Hold)"] --> DB
    T --> C
```

---

## 2. Part 1 Design Choices: Generate and Verify

1. **Evidence-First Full-Article Retrieval**:
   - Querying Wikidata (`wbsearchentities`, `wbgetentities`) and full plain-text English Wikipedia articles (`lastrevid` pinned) *before* generation restricts candidates to numbered snippets (`1..3` cited IDs per fact), each carrying its `[Section Heading]` and preceding sentence so scope is preserved.
   - **Thin topics & security**: Obscure topics (*Pterostichus ebeninus*, 1 Wikidata line) return `0` candidates (`$0.00019` spent) without padding. Wiki text is sanitized (`<`/`>` neutralized) and fenced inside `<untrusted_evidence_data>` as inert data.
2. **Word-Boundary Hard-Topic Framing**:
   - **Ambiguity (`Mercury`)**: Disambiguation pages split into up to 3 top senses (`planet`, `element`, `mythology`); each fact must name its sense explicitly or fail `clear_on_its_own`.
   - **Fiction (`Godzilla`), Religion (`Ganesha`) & Living People (`Lionel Messi`)**: Wikidata claims (`P31`, `P570`) and word-boundary regexes require film/story framing for fiction, believer attribution for supernatural claims, and objective dated facts without politics or gossip for living people.
3. **Two-Stage Verification Funnel (`$0.4034 / 1,000` Kept on Samples, `$0.3109 / 1,000` on Benchmark)**:
   - **Cost basis**: both runs executed on `$0`-billing free tiers; every figure is imputed from published paid rates (`src/config.py`). The sample mean hides an `11.6x` per-topic spread (`cow` alone costs `$2.9743 / 1,000`, nearly 6x the cap), and the cap breaks below `5.08` kept facts per topic against this sample's `6.3` - so `$0.50` is met on these 10 topics, not established at 1M-topic scale.
   - **Stage A (`$0` Deterministic Rules)**: Enforces `len <= 140`, single sentence, subject/sense presence, bare-singular grammar guard, hedge preservation (`may`, `prefer`, `possibly`, `suggests`, `unclear`), child-safety/dare regexes, Flesch-Kincaid/jargon bounds, tautology screen, belief/fiction framing, and numeric grounding (stopping a third of sample rejections at `$0`). These word rules are narrow keyword heuristics: the goldfish and entanglement-jargon strings were removed, while sparkler-like dare patterns remain, and the verifier carries the real semantic checks. Split by wording, the rules caught `3 / 4` verbatim assignment examples but only `2 / 8` paraphrases, so the probe's `12 / 12` is the pipeline's result, not the rule layer's.
   - **Stage B (`openai/gpt-oss-120b`, `temperature=0.0`, `low` reasoning)**: Audits survivors in chunks of up to `7` (`max_output_tokens=3200`), retrying any missing index and failing closed (`verifier_incomplete`) if still omitted. Passing facts beyond `max_kept=10` are recorded as rejected (`over_topic_cap`).
   - **Check #7 (`New`)**: Local SHA-256 hash, same-snippet/same-number check, lemma/trigram Jaccard, and int8 `BAAI/bge-small-en-v1.5` ONNX cosine (`>= 0.86`), with switchable `dedupe_scope` (`catalogue` vs `batch_only`).

---

## 3. Part 2 Prototype & Proposed 50M-Fact Scale Architecture

### Built Prototype (`SQLite WAL` + `Turso Cloud SQLite`)
- **Storage & Atomic Claims**: Local runs use `sqlite3` (WAL); the live Render service uses Turso `/v2/pipeline` conditional batches (issuing `ROLLBACK` if `COMMIT` fails). `reader_seen` uses atomic `INSERT OR IGNORE ... RETURNING fact_id` claims with lost-race refill so concurrent pods never repeat a fact. The per-fetch seen-lookup is **scoped to the request's candidate `fact_id`s** (`WHERE reader_id = ? AND fact_id IN (...)`, chunked at 400) rather than selecting the reader's whole history: against `PRIMARY KEY (reader_id, fact_id)` each lookup is an index seek, so the read is `O(candidates)` and independent of how many facts a reader has ever seen - without this, a reader with a 10,000-fact history paid a 10,000-row read to be served 5.
- **Matching, Caching & Recall**: `TopicMatcher` strips conversational filler (`"Messi facts"`), normalizes articles/plurals (including an irregular-plural table so `"octopi"`, `"oxen"` and `"geese"` resolve - they are correct English, not typos, and at `0.714` similarity `"octopi"` falls below the `0.75` typo gate), folds diacritics via NFKD so an accented alias and its plain spelling share one key (punctuation stripping previously shredded `"Pok<e-acute>mon"` into `"pok mon"`), maps Wikidata aliases (`"cow"`, `"bull"`, `"heifer"` to `Cattle`), and indexes **1-character deletions plus 2-character prefixes** (`d <= 1` on `3-5` chars, `d <= 2` on `6+` chars with `>= 75%` similarity) guarded by `english_common_words.txt`. Unknown misses record demand in `topic_miss_queue` (`29.341 ms` local p99) without LLM calls. Active facts sit in a bounded per-topic LRU cache (`60s` TTL). On the single-worker prototype (`25,069` facts), server `p99 = 34.941 ms` was measured in the `2,500`-request probe at `381.1 RPS`, while the `1,411.7 RPS` Locust run measured only client latency (`p99 = 95.0 ms`); `2,000 RPS` was not reached (`44.849 ms` server p99 on live Render + Turso, from only `30` requests so it equals the maximum). In the same `381.1 RPS` probe the **client-side p99 was `585.1 ms`** (`p50 = 86.6 ms`, load generator on the same machine), so `34.941 ms` is handler time, not what a caller saw. `POST /catalogue/ingest` re-fetches server evidence and runs `120B` fail-closed; `POST /facts/{id}/recall` writes a durable reason, evicts cache, and holds new facts citing recalled evidence.

### Scaling to Constraints (`50M` Facts, `1M` Topics, `5M` Readers, `2,000` RPS, `p99 < 50 ms`)
All components below beyond the single-worker prototype are **proposed, not built**:
- **Shared Alias Index (`1M` topics, `~6M` aliases - proposed, not built)**: Per-process Python dicts do not scale cleanly to `6M` aliases; workers instead `mmap` a shared read-only **MARISA / FST trie** (`~300-450 MB` shared physical RAM, `0` network hops).
- **Reaching `50M` Facts (`50` facts/topic mean - proposed, not built)**: The prototype caps `max_kept = 10` (`<= 10M` facts over `1M` topics). Reaching `50M` requires multi-pass section-chunked generation with higher per-topic caps on rich articles while thin topics remain `< 10`. Hot serving columns (`~180 B/fact`, `~9 GB`) sit in **Redis HA** + worker topic LRUs; full audit JSON (`~60 GB`) lives in hash-partitioned **NVMe PostgreSQL**, with cold rejections in **R2/S3**.
- **`100,000` Kept Facts/Day Throughput (`3M`/month - proposed, not built)**: At `59,905` tokens per `63` kept facts (`~951` tokens/kept in `benchmark_results.json`; `~1,035` in `ten_topics_run_summary.json`), `100K/day` consumes `~95M-104M` tokens/day (`~66K-72K` TPM) across an async worker pool reading **local Wikimedia XML/Enterprise dumps** (eliminating the prototype's `0.35s` live REST pacing).
- **What this plan does NOT show (stated plainly)**: at the required `100,000` kept facts/day, `50M` facts is a **500-day backfill**, costing roughly **`$15.5K`** at the measured `$0.3109 / 1,000` - and that holds only if yield and price hold. It also needs a mean of **`50` kept facts per topic** against the `6.9` this sample achieved under a `max_kept = 10` cap, so the multi-pass generation it depends on is untested and would raise the duplicate rate. The `New` check is currently a linear scan **within one topic**; cross-topic duplicate search at `50M` is not designed. The `1.6 GB` reader-history figure assumes roughly `10` topics per reader at `8-32 B`, an assumption not previously stated, and the `0..255` per-topic ordinals need an overflow and reuse rule for topics exceeding 256 facts.
- **Reader History (`5M` readers) & Global Recall (proposed, not built)**: Per-topic dense fact ordinals (`0..255`) pack each reader-topic history into an `8-32 B` bitmask (`~1.6 GB` in Redis) written synchronously through to partitioned PostgreSQL (`~4-6 ms`, `RPO = 0`, avoiding repeat facts if Redis fails before async write-behind). `POST /recall` broadcasts over **Redis Pub/Sub** (`< 1s` eviction, `60s` TTL backup).

| Projected Scale Component (*Proposed, Not Built*) | Sizing (`50M` facts, `2,000` RPS, `+3M` kept/mo) | Monthly Sync | Monthly w/ Groq Batch (50% Off) |
| :--- | :--- | ---: | ---: |
| **API Serving Tier** | 4 x 4-vCPU / 8 GB RAM pods + LB + shared `mmap` trie | `$160` | `$160` |
| **PostgreSQL HA** | 4 vCPU / 16 GB primary + replica, 250 GB NVMe | `$190` | `$190` |
| **Redis HA Cluster** | 2 x 16 GB multi-AZ (topic cache, bitmasks, Pub/Sub) | `$180` | `$180` |
| **Ingestion Workers & R2/S3** | 2 x 4-vCPU dump/ONNX workers + 500 GB cold audit | `$78` | `$78` |
| **Groq LLM Spend** | `3,000 x 1K` kept @ measured `$0.3109 / 1K` (`~2.85B` tok) | **`$933`** | **`$466`** |
| **Projected Monthly Total** | **Estimates only, not load-tested** | **`$1,541 / mo`** | **`$1,074 / mo`** |

---

## 4. Key Design Trade-Offs

- **Evidence-Bound RAG vs. Parametric Recall**: Restricting generation to retrieved wiki text omits trivia outside the article, but bounds fabrication and lets thin topics return `0` facts cleanly.
- **Hybrid `20B + 120B` vs. `20B` Solo**: The frozen prototype pairs `gpt-oss-20b` with `gpt-oss-120b` (`$0.3109/1K`), **but** `gpt-oss-20b` alone matched or beat the hybrid on external judge agreement (`94.20%` vs `93.22%` True & Safe; `43.48%` vs `42.37%` All 6 checks) at lower cost (`$0.1756/1K`) and latency (`948.8` vs `1,009.2 ms`/call), while both padded *Llanfair Kilgeddin* (`7/7` kept). I keep the hybrid deployed because samples and results were frozen on it; that a separate verifier is safer is my untested judgement.
- **Low Reasoning Effort & Synchronous Write-Through**: `low` reasoning keeps reasoning tokens to `24.2%` of sample cost (avoiding `medium` budget blowups), and synchronous `reader_seen` DB claims trade `~20-35 ms` write latency for zero repeat-fact risk across restarts.
