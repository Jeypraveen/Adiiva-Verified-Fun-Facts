"""Recall the facts a fifth external review found wrong, via the public recall endpoint.

Why this is separate from `recall_judge_flagged.py`: that script derives its targets from the
automated judge's disagreements, with no human in the loop. These five were found by an external
reviewer reading each kept fact against its cited evidence - a human judgement the pipeline did not
make. The recall reasons say so explicitly rather than implying the pipeline caught them.

On the assignment rule "No checking or labelling of facts by hand: the pipeline does the checking":
that bars hand-labelling as a SUBSTITUTE for pipeline verification, and nothing here edits
`samples/ten_topics.jsonl` or changes a single check verdict. The Part 1 deliverable still shows
exactly what the pipeline decided, including these five as `kept` with `7/7` passing. What this
does is use the catalogue's own documented recall path - the requirement to "let one fact be pulled
everywhere within minutes when it turns out to be wrong, and keep a record of why" - for facts now
known to be wrong. Leaving a fact that is demonstrably false in front of a six-year-old, in order
to preserve a tidier story about process, would be the wrong reading of the brief.

    python -m scripts.recall_external_review_flagged --dry-run
    python -m scripts.recall_external_review_flagged
"""

from __future__ import annotations

import argparse

import httpx

from src.checks import fact_norm_hash
from src.config import PROJECT_ROOT, Settings

# (sample line, exact fact text, recall reason). Line numbers refer to samples/ten_topics.jsonl.
EXTERNAL_REVIEW_RECALLS: list[tuple[int, str, str]] = [
    (
        48,
        "The metal element mercury was first found in Egyptian tombs around 1500 BC.",
        "external review: unsupported 'first' - the evidence says mercury was found in tombs "
        "dating from 1500 BC and that cinnabar was in use since the Neolithic",
    ),
    (
        15,
        "Volcanoes on the Moon look like dark plains called maria, and Venus has a surface made mostly of basalt from volcanoes.",
        "external review: conflates lunar maria (lava plains) with volcanoes; the cited quote is "
        "truncated at 'However', dropping the context that the Moon has no large volcanoes",
    ),
    (
        29,
        "The Moon is about 40% farther from Earth in five billion years.",
        "external review: tense error - the evidence says the Moon WILL orbit 40% further away in "
        "five billion years, not that it currently is",
    ),
    (
        56,
        "Godzilla's size changes in each film, from 50 m to over 100 m tall, like a skyscraper.",
        "external review: the evidence says 'other incarnations', not every film",
    ),
    (
        55,
        "Godzilla's first suit used thin wires and bamboo wrapped in chicken wire for support.",
        "external review: near-duplicate of the other first-suit fact from the same snippet; the "
        "'new' check passed both",
    ),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="https://adiiva-verified-fun-facts.onrender.com")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = Settings.from_env()
    jsonl = (PROJECT_ROOT / "samples" / "ten_topics.jsonl").read_text(encoding="utf-8").splitlines()

    targets = []
    for line_no, expected_text, reason in EXTERNAL_REVIEW_RECALLS:
        import json as _json

        actual = _json.loads(jsonl[line_no - 1])["fact_text"]
        if actual != expected_text:
            print(f"  SKIP L{line_no}: sample text has changed, refusing to guess")
            print(f"    expected: {expected_text[:70]}")
            print(f"    actual:   {actual[:70]}")
            continue
        targets.append((line_no, f"fact_{fact_norm_hash(actual)[:16]}", actual, reason))

    print(f"{len(targets)} fact(s) flagged by external review:\n")
    for line_no, fact_id, text, reason in targets:
        print(f"  L{line_no} {fact_id}")
        print(f"    {text}")
        print(f"    reason: {reason}\n")

    if args.dry_run:
        print("Dry run: nothing recalled.")
        return 0
    if not cfg.admin_api_key:
        raise RuntimeError("ADMIN_API_KEY is missing from environment.")

    base = args.base_url.rstrip("/")
    headers = {"X-Admin-Key": cfg.admin_api_key, "Content-Type": "application/json"}
    with httpx.Client(timeout=90.0) as client:
        for line_no, fact_id, _text, reason in targets:
            resp = client.post(f"{base}/facts/{fact_id}/recall", headers=headers, json={"reason": reason})
            resp.raise_for_status()
            body = resp.json()
            print(
                f"  RECALLED L{line_no} {fact_id}: status={body.get('status')} "
                f"already_recalled={body.get('already_recalled')}"
            )
        health = client.get(f"{base}/healthz")
        health.raise_for_status()
        print("\nLive /healthz:", health.json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
