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
        G["Batched generator<br/>Groq gpt-oss-20b, low reasoning"]
        E --> G --> D["$0 deterministic pre-checks"]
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

   → Querying Wikidata (`wbsearchentities`, `wbgetentities`) and full plain-text English Wikipedia articles (`lastrevid` pinned) *before* generation restricts candidates to numbered snippets (`1..3` cited IDs per fact), each carrying its `[Section Heading]` and preceding sentence so local scope is preserved.

   → **Thin topics & security**: Obscure topics (*Pterostichus ebeninus*, 1 Wikidata line) return `0` candidates (`$0.00019` spent) without padding. Wiki text is sanitized (`<`/`>` neutralized) and fenced inside `<untrusted_evidence_data>` as inert data.
2. **Word-Boundary Hard-Topic Framing**:

   → **Ambiguity (`Mercury`)**: Disambiguation pages split into up to 3 top senses (`planet`, `element`, `mythology`); each fact must name its sense explicitly or fail `clear_on_its_own`.

   → **Fiction (`Godzilla`), Religion (`Ganesha`) & Living People (`Lionel Messi`)**: Wikidata claims (`P31`, `P570`) and word-boundary regexes require film/story framing for fiction, believer attribution for supernatural claims, and objective dated facts without politics or gossip for living people.
3. **Two-Stage Verification Funnel (`$0.4034 / 1,000` Kept on Samples, `$0.3109 / 1,000` on Benchmark)**:

   → **Cost basis**: both runs executed on `$0`-billing free tiers; every figure is imputed from published paid rates (`src/config.py`). The `$0.4034` sample mean (`$0.5775 / 1,000` over the `44` surviving facts after `19` post-audit recalls, above `$0.50`) hides an `11.6x` per-topic spread (`cow` alone costs `$2.9743 / 1,000`, nearly 6x the cap), and the cap breaks below `5.08` kept facts/topic against `6.3` observed (`7.0` over the 9 non-thin topics) - so `$0.50` is met on `63` pipeline-kept facts, not on surviving facts or at 1M-topic scale.

   → **Stage A (`$0` Deterministic Rules)**: Enforces `len <= 140`, single sentence, subject/sense presence, grammar and hedge preservation, child-safety/dare regexes, Flesch-Kincaid/jargon bounds, tautology screen, belief/fiction framing, and numeric grounding (`18 / 54` sample rejections stopped at `$0`). These are narrow keyword heuristics (goldfish and entanglement strings were removed while sparkler-like dare patterns remain), catching `3 / 4` verbatim assignment examples vs `2 / 8` paraphrases.

   → **Stage B (`openai/gpt-oss-120b`, `temperature=0.0`, `low` reasoning)**: Audits survivors in chunks of `<= 7` (`max_output_tokens=3200`), retrying missing indices and failing closed (`verifier_incomplete`). Passing facts beyond `max_kept=10` record `over_topic_cap`.

   → **Check #7 (`New`)**: SHA-256 hash, same-snippet/same-number check, lemma/trigram Jaccard, and int8 `BAAI/bge-small-en-v1.5` ONNX cosine (`>= 0.86`), with switchable `dedupe_scope`.

---

## 3. Part 2 Prototype & Proposed 50M-Fact Scale Architecture

### Built Prototype (`SQLite WAL` + `Turso Cloud SQLite`)
- **Storage & Atomic Claims**: `sqlite3` (WAL) locally; Turso `/v2/pipeline` conditional batches live (`ROLLBACK` if `COMMIT` fails). `reader_seen` uses atomic `INSERT OR IGNORE ... RETURNING` claims with lost-race refill across pods, and scopes per-fetch seen checks to candidate `fact_id`s (`O(candidates)` index seeks).
- **Matching, Caching & Recall**: `TopicMatcher` strips query filler, normalizes articles and irregular plurals (`"octopi"` -> `Octopus`), folds NFKD diacritics, maps Wikidata aliases (`"cow"`, `"bull"` -> `Cattle`), and indexes **1-delete plus 2-char prefixes** (`d <= 1` on `3-5` chars, `d <= 2` on `6+` with `>= 75%` similarity) guarded by `english_common_words.txt`. Unknown misses record demand in `topic_miss_queue`; active facts sit in a per-topic LRU cache (`60s` TTL). Prior to the scoped `reader_seen` query (`25,069` local facts), handler `p99` was `34.941 ms` at `381.1 RPS` (client `p99 = 585.1 ms`) and Locust reached `1,411.7 RPS` (client `p99 = 95.0 ms` only; **`2,000 RPS` was not reached**; live Render + Turso handler `p99 = 44.849 ms` over `30` requests, equalling the max). `POST /catalogue/ingest` re-verifies server-side fail-closed; `POST /facts/{id}/recall` writes durable reasons (`19` facts recalled live, `44` active served) and holds recalled evidence.

### Scaling to Constraints (`50M` Facts, `1M` Topics, `5M` Readers, `2,000` RPS, `p99 < 50 ms`)
All components below beyond the single-worker prototype are **proposed, not built**:
- **Shared Alias Index (`1M` topics, `~6M` aliases - proposed, not built)**: Workers `mmap` a shared read-only **MARISA / FST trie** (`~300-450 MB` shared RAM, `0` network hops) swapped atomically off the request path.
- **Reaching `50M` Facts (`50` facts/topic mean - proposed, not built)**: Prototype caps `max_kept = 10` (`<= 10M` facts). Reaching `50M` requires multi-pass section-chunked generation on rich articles while thin topics stay `< 10`. Hot columns (`~180 B/fact`, `~9 GB`) sit in **Redis HA** + worker LRUs; full audit JSON (`~60 GB`) lives in partitioned **NVMe PostgreSQL**, cold rejections in **R2/S3**.
- **`100,000` Kept Facts/Day (`3M`/month - proposed, not built)**: At `951` (`benchmark_results.json`) to `1,214` (`76,458 / 63` in `ten_topics_run_summary.json`) tokens/kept fact, `100K/day` consumes **`~95M-121M` tokens/day (`~66K-84K` TPM)** across async workers reading **local Wikimedia dumps** (requiring paid/enterprise rate tiers).
- **What this plan does NOT show**: at `100K/day`, `50M` facts is a **500-day backfill** costing **`~$20.2K`** sync at `$0.4034 / 1,000` (`~$10.1K` Batch) only if yield holds at `50` facts/topic vs `6.3` (`7.0` non-thin) observed under `max_kept = 10`. Cross-topic `New` deduplication at `50M`, ordinal overflow past `255`, `10`-topics/reader bitmask assumptions, and egress/refresh costs are undesigned and unmeasured.
- **Reader History (`5M` readers) & Global Recall (proposed, not built)**: Per-topic `0..255` ordinals pack reader-topic history into `8-32 B` bitmasks (`~1.6 GB` in Redis) written synchronously through to partitioned PostgreSQL (`RPO = 0`), with **Redis Pub/Sub** recall eviction (`60s` TTL backup).

| Projected Scale Component (*Proposed, Not Built*) | Sizing (`50M` facts, `2,000` RPS, `+3M` kept/mo) | Monthly Sync | Monthly w/ Groq Batch (50% Off) |
| :--- | :--- | ---: | ---: |
| **API Serving Tier** | 4 x 4-vCPU / 8 GB RAM pods + LB + shared `mmap` trie | `$160` | `$160` |
| **PostgreSQL HA** | 4 vCPU / 16 GB primary + replica, 250 GB NVMe | `$190` | `$190` |
| **Redis HA Cluster** | 2 x 16 GB multi-AZ (topic cache, bitmasks, Pub/Sub) | `$180` | `$180` |
| **Ingestion Workers & R2/S3** | 2 x 4-vCPU dump/ONNX workers + 500 GB cold audit | `$78` | `$78` |
| **Groq LLM Spend** | `3,000 x 1K` kept @ current `$0.4034 / 1K` (`~3.64B` tok) | **`$1,210`** | **`$605`** |
| **Projected Monthly Total** | **Estimates only, not load-tested** | **`$1,818 / mo`** | **`$1,213 / mo`** |

---

## 4. Key Design Trade-Offs

- **Evidence-Bound RAG vs. Parametric Recall**: Restricting generation to retrieved wiki text omits outside trivia, but bounds open-ended fabrication and lets thin topics return `0` facts cleanly.
- **Hybrid `20B + 120B` vs. `20B` Solo**: The frozen prototype pairs `gpt-oss-20b` with `gpt-oss-120b` (`$0.3109/1K` benchmark, `$0.4034/1K` sample), **but** `gpt-oss-20b` solo achieved statistically indistinguishable judge agreement (`94.20%` vs `93.22%` True & Safe, `p = 1.0`; `43.48%` vs `42.37%` All-6) at `43.5%` lower cost (`$0.1756/1K`). I keep the hybrid deployed only because samples and results were frozen on it; that a separate verifier is safer is my untested judgement.
- **Low Reasoning Effort & Synchronous Write-Through**: `low` reasoning keeps reasoning tokens to `25.6%` of sample cost, and synchronous `reader_seen` DB claims trade `~20-35 ms` write latency for zero repeat-fact risk across restarts.
