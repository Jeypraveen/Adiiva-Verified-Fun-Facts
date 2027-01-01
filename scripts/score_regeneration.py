"""Score a regenerated sample set against GO/NO-GO criteria fixed BEFORE the run.

Why this exists: after spending a day on a change, it is very easy to look at the new numbers and
find a reason each regression is acceptable. The thresholds below were agreed while the outcome
was still unknown, so this script only reports whether they were met - it has no opinion.

Usage (compares a candidate JSONL against the committed baseline):

    python -m scripts.score_regeneration --candidate .cache/regen.jsonl
    python -m scripts.score_regeneration --candidate .cache/regen.jsonl \\
        --eval-json results/evaluation_results.json

Exit code 0 = GO (every criterion met), 1 = NO-GO. Judge criteria are skipped, and reported as
such, when no evaluation JSON is supplied - a GO cannot be declared on generation metrics alone.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT

BASELINE_JSONL = PROJECT_ROOT / "samples" / "ten_topics.jsonl"

# Fixed in advance. Do not edit these to make a run pass.
MIN_AGE6_FACTS = 10          # baseline: 2
MIN_TOPICS_SERVING_AGE6 = 6  # baseline: 2 of 9
MIN_TOTAL_KEPT = 55          # baseline: 69
MIN_TRUE_SAFE_AGREEMENT = 0.85    # baseline: 0.8986
MIN_ALL6_AGREEMENT = 0.3478       # baseline: 0.3478 (no regression)
MAX_COST_PER_1K = 0.50


def load_kept(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r.get("decision") == "kept"]


def summarize(kept: list[dict[str, Any]]) -> dict[str, Any]:
    by_topic = collections.Counter(r["topic_query"] for r in kept)
    age6_topics = {r["topic_query"] for r in kept if int(r["min_age"]) <= 6}
    return {
        "total_kept": len(kept),
        "age6_facts": sum(1 for r in kept if int(r["min_age"]) <= 6),
        "topics_serving_age6": len(age6_topics),
        "topics_with_facts": len(by_topic),
        "min_age_distribution": dict(sorted(collections.Counter(int(r["min_age"]) for r in kept).items())),
        "fun_distribution": dict(sorted(collections.Counter(int(r["fun_score"]) for r in kept).items())),
        "kept_per_topic": dict(by_topic),
        "empty_topics": [t for t, n in by_topic.items() if n == 0],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--baseline", type=Path, default=BASELINE_JSONL)
    ap.add_argument("--eval-json", type=Path, default=None)
    args = ap.parse_args()

    base = summarize(load_kept(args.baseline))
    cand = summarize(load_kept(args.candidate))

    print("=" * 72)
    print(f"{'metric':34}{'baseline':>14}{'candidate':>14}")
    print("=" * 72)
    for key in ("total_kept", "age6_facts", "topics_serving_age6", "topics_with_facts"):
        print(f"{key:34}{base[key]:>14}{cand[key]:>14}")
    print(f"\n  baseline min_age: {base['min_age_distribution']}")
    print(f"  candidate min_age: {cand['min_age_distribution']}")
    print(f"  baseline fun:     {base['fun_distribution']}")
    print(f"  candidate fun:     {cand['fun_distribution']}")
    print(f"\n  kept per topic (candidate): {cand['kept_per_topic']}")

    checks: list[tuple[str, bool, str]] = []
    checks.append(
        (f"facts with min_age<=6 >= {MIN_AGE6_FACTS}", cand["age6_facts"] >= MIN_AGE6_FACTS, f"{cand['age6_facts']}")
    )
    checks.append(
        (
            f"topics serving a 6-year-old >= {MIN_TOPICS_SERVING_AGE6}",
            cand["topics_serving_age6"] >= MIN_TOPICS_SERVING_AGE6,
            f"{cand['topics_serving_age6']}",
        )
    )
    checks.append(
        (f"total kept facts >= {MIN_TOTAL_KEPT}", cand["total_kept"] >= MIN_TOTAL_KEPT, f"{cand['total_kept']}")
    )

    # No topic that previously produced facts may fall to zero.
    lost = [t for t in base["kept_per_topic"] if cand["kept_per_topic"].get(t, 0) == 0]
    checks.append(("no topic dropped to zero kept", not lost, ", ".join(lost) if lost else "none"))

    if args.eval_json and args.eval_json.exists():
        ev = json.loads(args.eval_json.read_text(encoding="utf-8"))
        pr = ev["precision_and_recall_judge_agreement"]
        cost = ev["cost_analysis"]["measured_cost_per_1000_kept_usd"]
        ts = pr["judge_agreement_precision_true_and_safe"]
        a6 = pr["judge_agreement_precision_all_checks"]
        checks.append((f"judge True&Safe >= {MIN_TRUE_SAFE_AGREEMENT}", ts >= MIN_TRUE_SAFE_AGREEMENT, f"{ts}"))
        checks.append((f"judge All-6 >= {MIN_ALL6_AGREEMENT}", a6 >= MIN_ALL6_AGREEMENT, f"{a6}"))
        checks.append((f"cost per 1,000 <= {MAX_COST_PER_1K}", cost <= MAX_COST_PER_1K, f"{cost}"))
    else:
        checks.append(("judge criteria measured", False, "NOT RUN - evaluation JSON missing"))

    print("\n" + "=" * 72)
    for label, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:46} {detail}")
    print("=" * 72)

    if all(ok for _, ok, _ in checks):
        print("\nGO - every criterion met. Update all dependent numbers, then merge.")
        return 0
    print("\nNO-GO - delete the branch and submit the committed version unchanged.")
    print("Do not relax a threshold to turn this green.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
