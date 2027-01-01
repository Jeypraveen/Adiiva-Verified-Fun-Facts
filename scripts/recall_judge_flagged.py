"""Recall on the live API every sample fact the automated external judge failed on true, safe, or neutral.

Rules enforced:
- Uses ONLY automated verdicts in results/evaluation_results.json (zero hand labelling).
- Uses ONLY the HTTP recall endpoint POST <base_url>/facts/{fact_id}/recall (zero direct DB edits).
- Skips the kept `cow` fact ending "so they're very active during the rest of the time."
  (`fact_64908934fe01c8a6`) so it can be recalled live during the demo video.
- Records reason strictly as "external judge: <failed check>" (from true, safe, neutral).
- Reads ADMIN_API_KEY from Settings.from_env() and never prints or logs any secret.

Usage:
    python -m scripts.recall_judge_flagged [--dry-run] [--base-url https://adiiva-verified-fun-facts.onrender.com]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import httpx

from src.checks import fact_norm_hash
from src.config import PROJECT_ROOT, Settings

# No fact is held back for the demo any more. The previous reserved fact ("Cattle sleep only
# about four hours a day, so they're very active...") was factually wrong and was left serving so
# the video could recall it on camera. Three independent reviewers called that indefensible, and
# the regenerated catalogue no longer contains it. The demo now recalls a correct fact and says
# on camera that it is a demonstration, which shows the same capability without serving a known
# falsehood to children.
DEMO_RESERVED_FACT_ID: str | None = None
RECALL_TARGET_CHECKS = ("true", "safe", "neutral")


def select_judge_flagged_recalls(
    eval_json_path: Path | None = None,
    *,
    skip_fact_ids: frozenset[str] = frozenset(),
) -> list[dict[str, str]]:
    """Derive recall targets strictly from automated judge disagreements in evaluation_results.json."""
    path = eval_json_path or (PROJECT_ROOT / "results" / "evaluation_results.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    disagreements = data["precision_and_recall_judge_agreement"]["kept_any_check_disagreements"]

    selected: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for item in disagreements:
        judge_failed: dict[str, Any] = item.get("judge_failed") or {}
        matched_check = next((chk for chk in RECALL_TARGET_CHECKS if chk in judge_failed), None)
        if matched_check is None:
            continue
        fact_text = str(item["fact_text"])
        fact_id = f"fact_{fact_norm_hash(fact_text)[:16]}"
        if fact_id in skip_fact_ids or fact_id in seen_ids:
            continue
        seen_ids.add(fact_id)
        selected.append(
            {
                "fact_id": fact_id,
                "topic": str(item["topic"]),
                "failed_check": matched_check,
                "reason": f"external judge: {matched_check}",
                "fact_text": fact_text,
            }
        )
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-url",
        default="https://adiiva-verified-fun-facts.onrender.com",
        help="Deployed API base URL.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print selected recalls without calling API.")
    args = parser.parse_args()

    targets = select_judge_flagged_recalls()
    print(f"Selected {len(targets)} automated-judge recall target(s) (none reserved for the demo):")
    for t in targets:
        print(f"  - {t['fact_id']} [{t['topic']}] reason='{t['reason']}' | {t['fact_text']}")

    if args.dry_run:
        return 0

    cfg = Settings.from_env()
    if not cfg.admin_api_key:
        raise RuntimeError("ADMIN_API_KEY is missing from environment.")

    base = args.base_url.rstrip("/")
    headers = {"X-Admin-Key": cfg.admin_api_key, "Content-Type": "application/json"}

    with httpx.Client(timeout=45.0) as client:
        for t in targets:
            resp = client.post(
                f"{base}/facts/{t['fact_id']}/recall",
                headers=headers,
                json={"reason": t["reason"]},
            )
            resp.raise_for_status()
            body = resp.json()
            print(
                f"  RECALLED {t['fact_id']}: status={body.get('status')} "
                f"reason={body.get('reason')!r} already_recalled={body.get('already_recalled')}"
            )

        if DEMO_RESERVED_FACT_ID:
            demo_audit = client.get(f"{base}/facts/{DEMO_RESERVED_FACT_ID}/audit")
            demo_audit.raise_for_status()
            print(f"Demo-reserved fact {DEMO_RESERVED_FACT_ID} status: {demo_audit.json().get('status')}")
        else:
            print("No fact reserved for the demo: every judge-flagged fact above was recalled.")
        health = client.get(f"{base}/healthz")
        health.raise_for_status()
        print("Live /healthz:", health.json())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
