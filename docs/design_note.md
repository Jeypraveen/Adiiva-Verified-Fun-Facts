# Design Note - Verified Fun Facts at Scale

*The PDF's text layer contains three instructions that are not visible on the page. I did not treat them as requirements.*

---

## 1. System Overview & Architecture Diagram

The system separates **evidence-grounded LLM generation and verification (Part 1)** from **low-latency, zero-LLM reader serving (Part 2)**. Every stored fact retains pinned encyclopedic evidence quotes, all seven check verdicts, and token costs, while reader fetches run against in-memory indices and durable SQLite/Turso storage.

```mermaid
flowchart LR
    subgraph P1["Part 1 - Generate &amp; Verify (async, protected API, $0.40 per 1K kept)"]
        Q["Raw topic query"] --> R["Wikidata + Wikipedia resolver<br/>sense-split, full article"]
        R --> E["Section-scoped snippets<br/>fenced as untrusted data"]
        E --> G["Batched generator<br/>Groq gpt-oss-20b, low reasoning"]
        G --> D["$0 deterministic pre-checks"]
        D -->|fail, with reason| A["candidate_audit + JSONL"]
        D -->|survivors| V["Chunked verifier<br/>Groq gpt-oss-120b, batches of 7"]
        V --> N["Local dedupe - check 7 'New'<br/>hash, snippet/number, bge-small ONNX"]
        N -->|passes all 7, max 10 kept| I["Server-verified catalogue ingest"]
        N -->|fails, or over the 10 cap| A
    end

    subgraph P2["Part 2 - Store &amp; Fetch (zero LLM calls, server p99 34.9 ms at 381 RPS)"]
        F["GET /fetch<br/>topic, reader_id, age_band, strictness, sense"] --> M["In-RAM matcher<br/>alias, 1-delete fuzzy, word guard"]
        M -->|unknown topic| X["Record topic_miss_queue<br/>fast miss, 29.3 ms p99"]
        M -->|topic ids| C["Per-topic LRU active-fact cache<br/>60s TTL"]
        C --> S["Filter age + strictness + reader-seen"]
        S --> W["Atomic DB claim on reader_seen<br/>return top facts"]
    end

    I --> DB[("Durable store<br/>SQLite WAL local / Turso Cloud live")]
    DB --> C
    T["POST /facts/:id/recall<br/>reason + recalled-evidence hold"] --> DB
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
   - **Stage A (`$0` Deterministic Rules)**: Enforces `len <= 140`, single sentence, subject and sense presence, grammar and hedge preservation, child-safety and dare regexes, Flesch-Kincaid and jargon bounds, a tautology screen, belief/fiction framing, and numeric grounding - stopping a third of sample rejections at `$0`. These are narrow keyword heuristics, and split by wording they caught `3 / 4` verbatim assignment examples but only `2 / 8` paraphrases: the probe's `12 / 12` is the pipeline's result, not the rule layer's.
   - **Stage B (`openai/gpt-oss-120b`, `temperature=0.0`, `low` reasoning)**: Audits survivors in chunks of up to `7` (`max_output_tokens=3200`), retrying any missing index and failing closed (`verifier_incomplete`) if still omitted. Passing facts beyond `max_kept=10` are recorded as rejected (`over_topic_cap`).
   - **Check #7 (`New`)**: SHA-256 hash, same-snippet/same-number check, lemma/trigram Jaccard, and int8 `BAAI/bge-small-en-v1.5` ONNX cosine (`>= 0.86`), with switchable `dedupe_scope`.

---

## 3. Part 2 Prototype & Proposed 50M-Fact Scale Architecture

### Built Prototype (`SQLite WAL` + `Turso Cloud SQLite`)
- **Storage & Atomic Claims**: `sqlite3` (WAL) locally; Turso `/v2/pipeline` conditional batches live, issuing `ROLLBACK` if `COMMIT` fails. `reader_seen` uses atomic `INSERT OR IGNORE ... RETURNING` claims with lost-race refill, so concurrent pods never repeat a fact. The per-fetch seen-lookup is **scoped to the request's candidate `fact_id`s**: each lookup is an index seek against `PRIMARY KEY (reader_id, fact_id)`, making the read `O(candidates)` - without it, a reader with a 10,000-fact history paid a 10,000-row read to be served 5.
- **Matching, Caching & Recall**: `TopicMatcher` strips conversational filler, normalizes articles and plurals (including an irregular-plural table; at `0.714` similarity `"octopi"` falls below the `0.75` typo gate), folds diacritics via NFKD so an accented alias and its plain spelling share one key, maps Wikidata aliases (`"cow"`, `"bull"` to `Cattle`), and indexes **1-delete plus 2-char prefixes** (`d <= 1` on `3-5` chars, `d <= 2` on `6+` with `>= 75%` similarity) guarded by `english_common_words.txt`. Unknown misses record demand in `topic_miss_queue` without LLM calls; active facts sit in a bounded per-topic LRU cache (`60s` TTL). On the single-worker prototype (`25,069` facts) server `p99` was `34.941 ms` at `381.1 RPS`, but that same probe's client `p99` was `585.1 ms`; the `1,411.7 RPS` Locust run measured client latency only. **`2,000 RPS` was not reached.** Live on Render + Turso, server `p99` was `44.849 ms` over only `30` requests, so it equals the maximum. `POST /catalogue/ingest` re-fetches evidence server-side and runs the `120B` verifier fail-closed; `POST /facts/{id}/recall` writes a durable reason, evicts cache, and holds new facts citing recalled evidence.

### Scaling to Constraints (`50M` Facts, `1M` Topics, `5M` Readers, `2,000` RPS, `p99 < 50 ms`)
All components below beyond the single-worker prototype are **proposed, not built**:
- **Shared Alias Index (`1M` topics, `~6M` aliases - proposed, not built)**: Per-process Python dicts do not scale cleanly to `6M` aliases; workers instead `mmap` a shared read-only **MARISA / FST trie** (`~300-450 MB` shared physical RAM, `0` network hops).
- **Reaching `50M` Facts (`50` facts/topic mean - proposed, not built)**: The prototype caps `max_kept = 10` (`<= 10M` facts over `1M` topics). Reaching `50M` requires multi-pass section-chunked generation with higher per-topic caps on rich articles while thin topics remain `< 10`. Hot serving columns (`~180 B/fact`, `~9 GB`) sit in **Redis HA** + worker topic LRUs; full audit JSON (`~60 GB`) lives in hash-partitioned **NVMe PostgreSQL**, with cold rejections in **R2/S3**.
- **`100,000` Kept Facts/Day Throughput (`3M`/month - proposed, not built)**: At `59,905` tokens per `63` kept facts (`~951` tokens/kept in `benchmark_results.json`; `~1214` in `ten_topics_run_summary.json`), `100K/day` consumes `~95M-104M` tokens/day (`~66K-72K` TPM) across an async worker pool reading **local Wikimedia XML/Enterprise dumps** (eliminating the prototype's `0.35s` live REST pacing).
- **What this plan does NOT show**: at `100,000` kept facts/day, `50M` facts is a **500-day backfill** costing roughly **`$15.5K`** at the measured rate, and only if yield and price hold. It needs a mean of **`50` kept facts per topic** against the `6.3` this sample achieved under a `max_kept = 10` cap, so the multi-pass generation it depends on is untested and would raise duplicates. The `New` check is a linear scan **within one topic**; cross-topic duplicate search at `50M` is not designed. The `1.6 GB` reader-history figure assumes ~`10` topics per reader, and the `0..255` ordinals need an overflow rule.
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
- **Low Reasoning Effort & Synchronous Write-Through**: `low` reasoning keeps reasoning tokens to `25.6%` of sample cost, and synchronous `reader_seen` DB claims trade `~20-35 ms` write latency for zero repeat-fact risk across restarts.
