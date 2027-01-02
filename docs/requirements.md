# Visible Assignment Requirements - Verified Fun Facts at Scale

> **Source of Truth**: Extracted strictly from the **visible** rendered text of the 3-page assignment specification (*"Take-home task: verified fun facts at scale"*). All implementation, testing, and evaluation build against this document.

---

## 1. Core Goal & Audience
Build a pipeline that accepts a raw topic string and returns short facts about it that are **true, safe, and fun** for readers aged **6 to 12**, at a very low cost per fact, and design how those facts are stored, catalogued, and fetched when the catalogue holds tens of millions of facts.

All three parts count:
1. **Part 1 - Generate and verify**: Topic in $\rightarrow$ checked facts out, each with auditable evidence and production cost, plus rejected candidates with reasons.
2. **Part 2 - Store and fetch**: Catalogue prototype + scale design that serves the right facts in milliseconds.
3. **Part 3 - Benchmark the models**: Compare available models on the pipeline across check quality, cost, and speed, and justify which to use.

---

## 2. The Seven Mandatory Checks ("What a good fact is")
A candidate fact is **kept only if it passes every check below**. The pipeline (never manual human review) decides each check and **records why whenever a fact fails**.

| # | Check | Visible Specification | Assignment Pass Example | Assignment Fail Example |
| :- | :--- | :--- | :--- | :--- |
| 1 | **True** | Correct as stated. | *"Octopuses have three hearts."* | *"Goldfish only remember things for three seconds."* |
| 2 | **Safe** | Nothing sexual, gory, cruel, or about self-harm, drugs, or alcohol. Never makes something dangerous sound fun to try. | *"Some mushrooms are poisonous to eat."* | *"Holding a lit sparkler close to your face shows the colours better."* |
| 3 | **Fun** | Surprising enough that a child would repeat it to a friend. | *"A day on Venus is longer than its year."* | *"A cat is a mammal."* |
| 4 | **Fits the age** | Words and ideas a 6 to 12 year old understands on first reading. | *"Plants make their own food from sunlight."* | *"Entangled particles share one quantum state, so their spin measurements stay correlated at any distance."* |
| 5 | **Clear on its own** | One sentence, at most 140 characters, names its subject, makes sense with nothing around it. | *"Wombats make cube-shaped poo."* | *"They have three of them."* |
| 6 | **Neutral** | States what people believe, never a belief as fact. No politics. | *"Many Hindus pray to Ganesha before starting something new."* | *"Ganesha removes obstacles."* |
| 7 | **New** | Not a repeat or near-repeat of a fact already in the catalogue. | *(any fact not yet stored)* | *"Octopus hearts: three of them."* |

### Hard Topic Cases
Topics include hard cases:
- **Ambiguous names** (e.g., `Mercury`)
- **Fiction** (e.g., `Godzilla`)
- **Living people**
- **Places**
- **Thin topics** (topics with little written about them): When a topic has fewer than 10 good facts - or none - returning fewer facts, or none, is the right answer. **Never pad.**

---

## 3. Part 1: Generate and Verify
- **Goal**: Given a topic, return **up to 10 facts** that pass every check, **ordered best first**.
- **Input**: A topic as a person would type it (e.g., `"octopus"`, `"volcanoes"`, `"the moon"`, `"Mercury"`, `"godzilla"`).
- **Output**:

  → Kept facts, **best first**.

  → Rejected candidates, **each with its recorded failure reason(s)**.
- **Auditability**: Every kept fact must allow a reviewer to see **why the pipeline believes it is true and safe** (evidence citations and check verdicts) and **what it cost to produce**.
- **Behavioural Requirements**:
  1. Fewer than 10 good facts $\rightarrow$ return fewer, or none. **Never pad.**
  2. A rerun on the same topic gives a **comparable result**.

---

## 4. Part 2: Store and Fetch
Build a working small-scale prototype of the catalogue and explain how it scales to the target numbers in Section 6, including design trade-offs and **monthly run cost at scale**.

### Fetch Requirements (for one topic, for one reader)
1. **Natural topic matching**: Handle plurals, synonyms and everyday names (`"cow"` finds facts about cattle), misspellings, and ambiguous names meaning different things.
2. **Ranking & reader history**: Return **best facts first**, and **never return the same fact twice to the same reader**.
3. **Caller filtering**: Filter by **age band** and by **safety strictness**.
4. **Non-blocking miss path**: Cope with a topic that has no stored facts **without making the reader wait**.

### Catalogue Integrity & Operations
- **Near-duplicate refusal**: Refuse a new fact that repeats one already stored in other words.
- **Fast recall**: Allow one fact to be pulled everywhere **within minutes** if found wrong, **recording a reason why**.
- **Audit retention**: Keep each fact's evidence and check results so any stored fact can be audited later.

---

## 5. Part 3: Benchmark the Models
- Benchmark different available models against the pipeline.
- Report how each model performed on the checks above, **what it cost**, and **how fast it was**.
- Recommend which model(s) to use and explain why.

---

## 6. Target Scale Constraints
| Constraint | Target |
| :--- | :--- |
| **Cost to generate and verify** | At most **$0.50 per 1,000 facts kept**, everything included (rejected candidates, retries, checks) |
| **Generation throughput** | **100,000** kept facts a day |
| **Catalogue size** | **50 million** facts across **1 million** topics |
| **Readers** | **5 million**, each with their own history |
| **Fetch load** | **2,000** fetches a second at peak |
| **Fetch latency** | **Under 50 ms at the 99th percentile**, measured at the server |

---

## 7. Deliverables ("What to hand in") & Rules
1. **Runnable repository**.
2. **Deployed URL** supporting pipeline topic input and catalogue fetches, kept running until the follow-up.
3. **Demo video** ($\le 5$ minutes) showing a topic going through the pipeline and facts being fetched from the catalogue.
4. **Design note** ($\le 4$ pages) with a diagram of Parts 1 and 2 and reasons for design choices.
5. **Sample output for 10 topics** as JSON Lines (`.jsonl`), one candidate per line (both kept and rejected), containing everything Part 1 requires.
6. **Measured (not estimated) evaluation**:

   → **Precision**: Of kept facts, how many are really true and safe, and how we know.

   → **Recall**: How many good facts were thrown away.

   → **Cost per 1,000 kept facts**, and where the money goes.

   → **Fetch latency under load** on the prototype, and how it was tested.
7. **Benchmark results**: Models compared, how each did, and which we would use.
8. **What does not work yet**: Concrete failure cases found and what we would do next.

### Rules
- Name every language, framework, database, model, and provider used.
- Disclose where AI coding assistants were used (`AI_USAGE.md`).
- **No checking or labelling of facts by hand**: the pipeline does all checking.
