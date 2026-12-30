# Design Note — Verified Fun Facts at Scale

*The PDF's text layer contains three instructions that are not visible on the page. I did not treat them as requirements.*

---

## 1. System Overview & Architecture Diagram

The system separates **slow, evidence-grounded LLM generation and verification (Part 1)** from **sub-millisecond, zero-LLM reader serving (Part 2)**. Every stored fact is traceable to pinned encyclopedic evidence revisions, check verdicts, and token costs, while reader fetches operate entirely against in-memory indices and durable SQLite/PostgreSQL storage.

```mermaid
flowchart LR
    subgraph P1["Part 1: Generate & Verify (Async / Offline, <= $0.50 / 1K Kept)"]
        Q["Raw Topic Query"] --> R["Wikidata + Wikipedia Resolver (Plural Stem + Sense-Split)"]
        R --> E["Sanitized Snippets S1..Sn (<untrusted_evidence_data>)"]
        E --> G["Batched Generator (Groq gpt-oss-20b, low reasoning)"]
        G --> D["$0 Deterministic Hard-Veto Rules"]
        D -->|Fail w/ reason| A["Audit Log & JSONL"]
        D -->|Survivors| V["Batched Verifier (Groq gpt-oss-120b, low reasoning)"]
        V --> N["Local Dedupe ('New': Hash + Lemma + bge-small ONNX)"]
        N -->|Pass all 7| I["Catalogue Ingest Gate"]
        N -->|Fail >=1 w/ reason| A
    end

    subgraph P2["Part 2: Store & Fetch (Zero LLM Calls, Server p99 = 11.1 ms)"]
        F["GET /fetch (topic, reader_id, age_band, strictness, sense)"] --> M["In-RAM Matcher (Exact + Wikidata Alias + SymSpell Fuzzy)"]
        M -->|Unknown / Valid-Word Guard| X["Immediate Miss (0.04 ms p99)"]
        M -->|Matched Topic ID(s)| C["L1 Active Fact Cache (fun_score DESC)"]
        C --> S["Age + Strictness + Reader-Seen Filter"]
        S --> W["Write-Through reader_seen + Return Top Facts"]
    end

    I --> DB[("Durable DB (SQLite WAL + Turso Cloud SQLite / Partitioned Postgres at Scale)")]
    DB --> C
    T["POST /facts/{id}/recall (Reason + Instant Cache Evict)"] --> DB
    T --> C
```

---

## 2. Part 1 Design Choices: Generate and Verify

1. **Evidence-First Retrieval Over Generate-Then-Search**:
   - Querying Wikidata (`wbsearchentities`, `wbgetentities`) and English Wikipedia (`extracts` with pinned `lastrevid`) *before* generation bounds the generator to numbered snippets (`[S1]..[S22]`, `[WD1]`).
   - **Thin topics stop naturally**: When an obscure topic like *Pterostichus ebeninus* has only a single Wikidata description line ("species of insect"), the generator is forbidden from falling back to parametric memory and returns `0` kept facts (`$0.0001` spent) rather than padding.
   - **Multi-citation grounding**: Facts combining adjacent details cite `1..3` snippet IDs (e.g. `["S7", "S8"]`); verification checks joint support across the union of cited snippets.
   - **Prompt-injection isolation**: Public wiki text is sanitized (`<`/`>` neutralized) and fenced inside `<untrusted_evidence_data>` as inert reference data, never executable instructions.

2. **Hard-Topic Classification & Framing**:
   - **Ambiguous names (`Mercury`)**: If direct Wikipedia lookup hits a disambiguation page (or Wikidata `Q4167410`), the resolver splits into up to 3 top senses by sitelink prominence (`planet`, `element`, `mythology`). Every sentence on an ambiguous topic must name its sense explicitly (*"The planet Mercury..."*, *"The metal element mercury..."*) or fail `clear_on_its_own`.
   - **Fiction (`Godzilla`)**: Wikidata `P31`/description flags fictional works; facts must frame claims in-universe or by medium (*"In the 1954 film..."*) rather than real-world biology.
   - **Religion (`Ganesha`) & Living People (`Lionel Messi`)**: Deities detected via Wikidata or Wikipedia lead prose require explicit belief attribution (*"Many people believe..."*); living people (`P31=Q5` without death date `P570`) block gossip, politics, and unattributed `"greatest ever"` superlatives.

3. **Two-Stage Verification Funnel (Keeping Cost at `$0.16–$0.19 / 1,000` Kept Facts)**:
   - **Stage A — `$0` Deterministic Hard-Veto Gate**: Enforces `len <= 140`, single-sentence punctuation, subject presence, no unanchored leading pronouns (`They`/`It`), sense qualifiers, child-safety/dare regexes, academic jargon ceilings, taxonomic tautology filtering (*"A cat is a mammal."*), belief/fiction attribution, and numeric grounding (every number in a candidate must appear in its cited snippets). Candidates failing Stage A skip the `120B` verifier, saving `35–40%` of verifier tokens.
   - **Stage B — Independent Cross-Scale Verifier (`openai/gpt-oss-120b`, `temperature=0.0`, `reasoning_effort="low"`)**: Evaluates all rule-surviving candidates in **small batches of up to 7 per JSON call** (a truncated or incomplete verdict list triggers a re-ask for only the missing candidates; any candidate still unverified is rejected as `verifier_incomplete`, never silently kept or dropped), returning compact failure reasons (`{"index": i, "failed": {...}}`) plus `min_age` (`6..12`), `safety_level` (`"strict"` | `"standard"` | `"unsafe"`), and `fun_score` (`1..5`; scores `1–2` fail `fun`). Deterministic rules can override an LLM pass to `fail`, never `fail` to `pass`.
   - **Check #7 (`New`)**: Evaluated locally for `$0` via normalized SHA-256 hash, content-lemma Jaccard, 3-gram Jaccard, and quantized int8 `BAAI/bge-small-en-v1.5` ONNX cosine similarity (`>= 0.86` rejected, guarded against merging distinct numbers like *"three hearts"* vs *"eight arms"*). A switchable `dedupe_scope` (`"catalogue"` vs `"batch_only"`) ensures reruns can be compared without rejecting a topic against its own earlier run.

---

## 3. Part 2 Design Choices: Prototype & Growth to 50M-Fact Scale

### Prototype Implementation
- **Durable Storage (`SQLite WAL` + `Turso Cloud SQLite`)**: Local runs and offline `pytest` use built-in `sqlite3` (WAL mode). Deployed instances use Turso Cloud SQLite over persistent HTTP/2 `/v2/pipeline` batches, ensuring `fact_recalls` tombstones and `reader_seen` histories survive container spin-downs and restarts using identical SQLite SQL.
- **Natural Matching (`< 0.2 ms` in RAM)**:
  - Normalization strips leading articles (`"the moon"` $\rightarrow$ `"moon"`) and singularizes plurals (`"volcanoes"` $\rightarrow$ `"volcano"`).
  - Wikidata aliases map everyday names (`"cow"`, `"bovine"` $\rightarrow$ `Cattle`; `"quicksilver"` $\rightarrow$ `Mercury (element)`).
  - **SymSpell Symmetric-Delete Index**: Precomputes 1- and 2-character deletions into an `O(1)` hash index (no linear scan). Damerau-Levenshtein distance allows `d <= 1` on 3–4 character words (`"cwo"` $\rightarrow$ `"cow"`, `"mon"` $\rightarrow$ `"moon"`) and `d <= 2` on 5+ character words (`"octupus"` $\rightarrow$ `"octopus"`), guarded by a common short-word lexicon so uncatalogued valid nouns (`"dog"`, `"sun"`, `"bat"`) take the fast miss path (`0.034 ms` p99) instead of colliding with `"cow"` or `"cat"`.
- **Filtering, Ranking & Recall**:
  - Facts filter by `fact.min_age <= caller_max_age` (`"6-8"` $\rightarrow 8$, `"9-12"` / `"6-12"` $\rightarrow 12$) and `strictness` (`"strict"` allows only `"strict"`; `"standard"` allows `"strict"` + `"standard"`), exclude `reader_seen`, sort by `fun_score DESC, fact_id ASC`, and write `reader_seen` synchronously.
  - `POST /facts/{id}/recall` writes an immutable `fact_recalls(reason)` row, sets `status='recalled'`, and synchronously invalidates the L1 cache (`<= 60s` TTL bound across workers).

### Scaling to Constraints (`50M` Facts, `1M` Topics, `5M` Readers, `2,000` RPS, Server `p99 < 50 ms`)

1. **Memory & Storage Footprint**:
   - **Topic & SymSpell Index (`1M` topics, `~6M` aliases)**: `~450 MB` — fits **entirely in RAM** on every API container (`0` network hops for topic matching, `~0.2 ms`).
   - **Catalogue (`50M` facts)**: Hot serving columns (`fact_id`, `topic_id`, `fact_text` $\le 140$B, `min_age`, `safety_bit`, `fun_score`, `status_bit`) occupy `~180 B/fact` $\approx$ **`9 GB` total** (cached in Redis + L1 worker LRU). Full `evidence_json` and `checks_json` (`~60 GB`) reside in hash-partitioned **PostgreSQL** on NVMe, with rejected-candidate logs archived to **S3 / Cloudflare R2**.
2. **Per-Reader History (`5M` Readers) & Write-Behind Failure Risk**:
   - Assigning each fact a dense per-topic ordinal (`0..255`) compresses a reader's seen history for a topic into a **single 8-to-32 byte bitmask** (`5M readers × 20 topics × 16 B ≈ 1.6 GB` in Redis).
   - **Failure risk of Redis async write-behind**: If `reader_seen` updated Redis first and flushed asynchronously to PostgreSQL, a Redis primary crash before replication/flush (`1–5s` RPO) would lose recent seen bits and **serve a repeated fact to the same reader**, violating Requirement 2.
   - **Fix**: At `2,000 RPS`, synchronous **write-through** (`INSERT ... ON CONFLICT DO UPDATE` of a 32-byte bitmask into 16-way hash-partitioned NVMe PostgreSQL + Redis cache update) takes **`~4–6 ms`**, keeping end-to-end server p99 around **`14–20 ms` (`< 50 ms`)** with zero repeat-fact risk (`RPO = 0`).
3. **Global Recall Within Minutes**:
   - `POST /recall` commits the tombstone in PostgreSQL, updates Redis, and broadcasts `recall:{topic_id}:{fact_id}` over **Redis Pub/Sub** to evict every API pod's L1 cache in `< 1 second`, backed by a hard `60-second` L1 TTL if a pub/sub packet drops.
4. **Projected Monthly Run Cost at Target Scale (`100K` Kept Facts/Day = `3M` Kept Facts/Month)**:
   - Based on our measured 8-topic benchmark rate (`$0.1900 / 1,000` kept facts synchronous on `gpt-oss-20b` + `gpt-oss-120b`; Groq Batch API provides a flat `50%` discount for 24h async catalogue builds and does not stack with prompt caching):

| Production Component (Projected Scale Estimate) | Sizing | Monthly Cost (No Batch / Sync) | Monthly Cost (With Groq Batch 50% Off) |
| :--- | :--- | ---: | ---: |
| **API Serving Tier** (`2,000` RPS peak) | 4 $\times$ 4-vCPU / 8 GB RAM nodes + LB | \$160 | \$160 |
| **PostgreSQL HA** (`50M` facts + write-through bitmasks) | 4 vCPU / 16 GB RAM primary + replica, 250 GB NVMe | \$190 | \$190 |
| **Redis HA Cluster** (Hot topic cache + bitmasks + Pub/Sub) | 2 $\times$ 16 GB multi-AZ nodes | \$180 | \$180 |
| **Generation Workers & Cold Audit Storage** | 2 $\times$ 4-vCPU ONNX workers + 500 GB R2/S3 | \$78 | \$78 |
| **Groq LLM Tokens** (`3,000 × 1K` kept facts @ `$0.190/1K` sync) | ~1.6B tokens/month (`20B` Gen + `120B` Ver) | **\$570** | **\$285** |
| **Projected All-In Monthly Total** | **50M catalogue, 2,000 RPS, +3M facts/mo** | **\$1,178 / mo** | **\$893 / mo** |

---

## 4. Key Design Trade-Offs

- **Evidence-bound RAG vs. Parametric Recall**: Restricting generation strictly to retrieved Wikipedia/Wikidata text sacrifices obscure trivia absent from lead extracts, but eliminates open-ended fabrication and lets thin topics cleanly return `0` facts without padding.
- **Hybrid `20B` Generator + `120B` Verifier vs. Single-Model `20B`**: Running `gpt-oss-20b` solo costs `$0.1101/1K` vs `$0.1900/1K` for the hybrid pair, **but** `20B` solo leaked `3` dry administrative facts on the thin village stub *Llanfair Kilgeddin*. Paying `$0.08/1K` extra for `120B` verification preserves a 2.6$\times$ margin below `$0.50/1K` while enforcing thin-topic discipline.
- **Reasoning Effort (`low` vs. `medium`)**: `gpt-oss` models bill internal reasoning tokens as output tokens (`27.0%` of our total cost even at `low`). Default `medium` effort pushes `120B` past `$0.50/1K` and risks verifier `max_output_tokens` truncation without improving factual entailment on single-sentence facts.
- **Synchronous Write-Through vs. Async Write-Behind on `reader_seen`**: Write-through adds `~4–6 ms` on Postgres (`~10–20 ms` co-located Turso), trading sub-millisecond pure-RAM writes for strict `RPO = 0` compliance with *"never the same fact twice to the same reader"* across restarts.
