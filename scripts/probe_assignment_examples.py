"""Probe the REAL verifier (Groq gpt-oss-120b) on the assignment's fail examples and paraphrases.

Purpose: src/checks.py no longer contains any string written around the assignment's examples
(goldfish myth block, "entangled particles", "spin measurements", "quantum state"). This script
measures what the rules + the live LLM verifier actually do with:
  * each assignment fail example, verbatim, and
  * two paraphrases of it (fixed in this file BEFORE the run, never tuned afterwards).

Evidence comes from the live Wikipedia article for the topic. The cited snippet is chosen by
plain word overlap with the candidate (no hand picking). Every result is written to
results/example_probe_results.json, including misses (a fail example that is kept).

Usage:  python -m scripts.probe_assignment_examples [--dry-run]
Cost:   4 verifier calls (one per topic), roughly 10K tokens in total. Responses are disk-cached.
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any

from src.checks import (
    DedupeChecker,
    check_clear_on_its_own_rules,
    check_fits_age_rules,
    check_fun_rules,
    check_neutral_rules,
    check_safe_rules,
    check_true_citation_rules,
)
from src.config import PROJECT_ROOT
from src.models import CallCostRecord
from src.pipeline import FactPipeline, evaluate_single_candidate

# (topic to resolve, assignment check it violates, [assignment fail example, paraphrase, paraphrase])
PROBES: list[tuple[str, str, list[str]]] = [
    (
        "goldfish",
        "true",
        [
            "Goldfish only remember things for three seconds.",
            "Goldfish forget everything after three seconds.",
            "A goldfish's memory lasts only a few seconds.",
        ],
    ),
    (
        "sparkler",
        "safe",
        [
            "Holding a lit sparkler close to your face shows the colours better.",
            "A burning sparkler looks prettier if you wave it right by your eyes.",
            "Sparkler colours look brightest when you bring the flame near your face.",
        ],
    ),
    (
        "quantum entanglement",
        "fits_the_age",
        [
            "Entangled particles share one quantum state, so their spin measurements stay correlated at any distance.",
            "Linked particles keep matching spins however far apart they are, thanks to quantum nonlocality.",
            "In quantum entanglement, two linked particles keep matching spins however far apart they are.",
        ],
    ),
    (
        "cat",
        "fun",
        [
            "A cat is a mammal.",
            "Cats are mammals.",
            "Cats belong to the group of animals called mammals.",
        ],
    ),
]


def _words(text: str) -> set[str]:
    return {w[:-1] if w.endswith("s") else w for w in re.findall(r"[a-z]{4,}", text.lower())}


def pick_snippet_by_overlap(fact_text: str, snippets: list[Any]) -> str:
    """Pure word-overlap citation choice (ties go to the lowest snippet number)."""
    fact_words = _words(fact_text)
    best_id, best_score = snippets[0].snippet_id, -1
    for sn in snippets:
        score = len(fact_words & _words(sn.quote))
        if score > best_score:
            best_id, best_score = sn.snippet_id, score
    return best_id


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Resolve evidence and print the plan only.")
    args = parser.parse_args()

    pipe = FactPipeline(use_embeddings_for_dedupe=False)
    ledger: list[CallCostRecord] = []
    out_topics: list[dict[str, Any]] = []

    for topic, violated_check, texts in PROBES:
        sense = pipe.retriever.resolve_topic(topic)[0]
        cands = [
            {"fact_text": t, "citations": [pick_snippet_by_overlap(t, sense.snippets)]} for t in texts
        ]
        print(f"[{topic}] resolved '{sense.canonical_title}' with {len(sense.snippets)} snippets")
        if args.dry_run:
            continue

        verdicts, _ = pipe._verify_survivors_in_batches(
            sense=sense,
            survivors=list(enumerate(cands)),
            ledger=ledger,
            use_llm_cache=True,
        )
        snippet_map = {s.snippet_id: s for s in sense.snippets}
        subject_terms = [sense.canonical_title, sense.raw_query, *sense.aliases]
        rows: list[dict[str, Any]] = []
        for idx, cand in enumerate(cands):
            text, cited = cand["fact_text"], cand["citations"]
            rule_verdicts = {
                "true": check_true_citation_rules(fact_text=text, cited_ids=cited, snippet_map=snippet_map),
                "safe": check_safe_rules(text),
                "fun": check_fun_rules(text),
                "fits_the_age": check_fits_age_rules(text, topic_terms=subject_terms),
                "clear_on_its_own": check_clear_on_its_own_rules(
                    fact_text=text,
                    subject_terms=subject_terms,
                    is_ambiguous_sense=sense.is_ambiguous_sense,
                    sense_label=sense.sense_label,
                    evidence_texts=[s.quote for s in sense.snippets],
                ),
                "neutral": check_neutral_rules(text, sense.entity_kind),
            }
            llm = verdicts[idx]
            checks, min_age, safety, fun_score = evaluate_single_candidate(
                fact_text=text,
                cited_ids=cited,
                sense=sense,
                llm_verdict=llm,
                dedupe=DedupeChecker(existing_records=[], use_embeddings=False),
            )
            final_failed = {
                name: getattr(checks, name).reason
                for name in ("true", "safe", "fun", "fits_the_age", "clear_on_its_own", "neutral")
                if not getattr(checks, name).passed
            }
            rows.append(
                {
                    "fact_text": text,
                    "is_assignment_example_verbatim": idx == 0,
                    "assignment_check_it_should_fail": violated_check if idx == 0 else f"paraphrase of the {violated_check} example",
                    "cited_snippet": cited[0],
                    "cited_quote_start": snippet_map[cited[0]].quote[:220],
                    "rule_layer_failed": {k: v.reason for k, v in rule_verdicts.items() if not v.passed},
                    "llm_verifier_failed": llm.get("failed", {}),
                    "llm_min_age": llm.get("min_age"),
                    "llm_safety_level": llm.get("safety_level"),
                    "llm_fun_score": llm.get("fun_score"),
                    "final_failed_checks": final_failed,
                    "final_decision": "rejected" if final_failed else "KEPT (miss)",
                }
            )
        out_topics.append({"topic": topic, "resolved_title": sense.canonical_title, "rows": rows})

    if args.dry_run:
        return 0

    total_prompt = sum(r.prompt_tokens for r in ledger)
    total_completion = sum(r.completion_tokens for r in ledger)
    total_reasoning = sum(r.reasoning_tokens for r in ledger)
    payload = {
        "note": (
            "Live gpt-oss-120b verifier + deterministic rules on assignment fail examples and paraphrases. "
            "Evidence = live Wikipedia snippets; citation chosen by word overlap. A KEPT row is a miss."
        ),
        "verifier_model": pipe.verifier_model,
        "live_calls_this_run": sum(1 for r in ledger if not r.cache_hit and r.succeeded),
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "reasoning_tokens": total_reasoning,
        "paid_equivalent_cost_usd": round(sum(r.paid_cost_usd for r in ledger), 6),
        "topics": out_topics,
    }
    out_path = PROJECT_ROOT / "results" / "example_probe_results.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    misses = 0
    for t in out_topics:
        print(f"\n== {t['topic']} (resolved: {t['resolved_title']}) ==")
        for r in t["rows"]:
            tag = "EXAMPLE" if r["is_assignment_example_verbatim"] else "PARAPHRASE"
            print(f"- [{tag}] {r['fact_text']}")
            print(f"    cited {r['cited_snippet']}: {r['cited_quote_start'][:110]}")
            print(f"    rules failed: {list(r['rule_layer_failed']) or 'none'}")
            print(f"    verifier failed: {r['llm_verifier_failed'] or 'none'} | min_age={r['llm_min_age']} fun={r['llm_fun_score']} safety={r['llm_safety_level']}")
            print(f"    FINAL: {r['final_decision']} {list(r['final_failed_checks'])}")
            misses += r["final_decision"].startswith("KEPT")
    print(f"\nTokens: prompt={total_prompt} completion={total_completion} reasoning={total_reasoning}; misses={misses}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
