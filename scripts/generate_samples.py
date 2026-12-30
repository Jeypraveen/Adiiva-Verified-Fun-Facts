"""CLI runner for Part 1 sample generation with token-budget preflight check.

Usage examples:
  # 1. Zero-token preflight estimate (fetches free Wikipedia/Wikidata evidence only):
  python -m scripts.generate_samples --dry-run

  # 2. Single-topic live smoke test (<5K tokens):
  python -m scripts.generate_samples --topics octopus --output samples/smoke_octopus.jsonl

  # 3. Full 10-topic sample output (requires --confirm-over-30k if uncached estimate > 30K):
  python -m scripts.generate_samples --confirm-over-30k --output samples/ten_topics.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import PROJECT_ROOT, Settings
from src.pipeline import FactPipeline, write_results_jsonl

DEFAULT_TEN_TOPICS = [
    "octopus",
    "volcanoes",
    "the moon",
    "Mercury",
    "Godzilla",
    "Ganesha",
    "fireworks",
    "cow",
    "Lionel Messi",
    "Pterostichus ebeninus",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and verify fun facts (Part 1).")
    parser.add_argument("--topics", nargs="*", default=DEFAULT_TEN_TOPICS)
    parser.add_argument("--output", type=str, default="samples/ten_topics.jsonl")
    parser.add_argument("--dry-run", action="store_true", help="Estimate token count without calling LLMs.")
    parser.add_argument(
        "--confirm-over-30k",
        action="store_true",
        help="Explicit confirmation required when estimated live token usage exceeds 30,000.",
    )
    parser.add_argument(
        "--no-llm-cache",
        action="store_true",
        help="Bypass LLM disk cache (for uncached rerun comparability tests).",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    pipeline = FactPipeline(settings=settings)

    estimates = [pipeline.estimate_topic_tokens(t) for t in args.topics]
    total_est_tokens = sum(e["estimated_tokens"] for e in estimates)
    total_est_calls = sum(e["estimated_calls"] for e in estimates)
    tot_gen_tok = sum(e["generator_tokens"] for e in estimates)
    tot_ver_tok = sum(e["verifier_tokens"] for e in estimates)
    tot_gen_calls = sum(e["generator_calls"] for e in estimates)
    tot_ver_calls = sum(e["verifier_calls"] for e in estimates)

    print("=== PREFLIGHT TOKEN ESTIMATE (Evidence Retrieved, 0 LLM Tokens Spent) ===")
    for e in estimates:
        print(
            f"  - {e['topic']:<24} | senses={e['senses']} {e['sense_titles']} "
            f"| snippets={e['snippet_counts']} ({e['snippet_chars']:,} chars) "
            f"| gen=~{e['generator_tokens']:,} ({e['generator_calls']}c) "
            f"| ver=~{e['verifier_tokens']:,} ({e['verifier_calls']}c)"
        )
    print(
        f"TOTAL ESTIMATED: {total_est_calls} LLM calls (~{total_est_tokens:,} tokens) -> "
        f"{pipeline.generator_model}: {tot_gen_calls} calls (~{tot_gen_tok:,} tok), "
        f"{pipeline.verifier_model}: {tot_ver_calls} calls (~{tot_ver_tok:,} tok)."
    )

    if args.dry_run:
        return 0

    if total_est_tokens > 30_000 and not args.confirm_over_30k:
        print(
            f"\nGUARD TRIGGERED: Estimated tokens (~{total_est_tokens:,}) > 30,000 threshold. "
            "Ask user permission and re-run with --confirm-over-30k.",
            file=sys.stderr,
        )
        return 2

    results = []
    catalogue_facts: list[str] = []
    for topic in args.topics:
        res = pipeline.run_topic(
            topic,
            catalogue_existing_facts=catalogue_facts,
            dedupe_scope="catalogue",
            use_llm_cache=not args.no_llm_cache,
        )
        catalogue_facts.extend(f.fact_text for f in res.kept_facts)
        results.append(res)
        print(
            f"[DONE] {topic:<24} | kept={len(res.kept_facts):>2} | rejected={len(res.rejected_candidates):>2} "
            f"| prompt_tok={res.total_prompt_tokens:>5} | comp_tok={res.total_completion_tokens:>5} "
            f"(reasoning={res.total_reasoning_tokens:>4}) | cost=${res.total_cost_usd:.6f}"
        )

    out_path = Path(args.output) if Path(args.output).is_absolute() else PROJECT_ROOT / args.output
    n_lines = write_results_jsonl(results, out_path)

    tot_kept = sum(len(r.kept_facts) for r in results)
    tot_rej = sum(len(r.rejected_candidates) for r in results)
    tot_p = sum(r.total_prompt_tokens for r in results)
    tot_c = sum(r.total_completion_tokens for r in results)
    tot_r = sum(r.total_reasoning_tokens for r in results)
    tot_cost = sum(r.total_cost_usd for r in results)
    per_1k = (tot_cost / tot_kept * 1000.0) if tot_kept else 0.0

    summary = {
        "topics_count": len(results),
        "jsonl_lines": n_lines,
        "kept_facts": tot_kept,
        "rejected_candidates": tot_rej,
        "total_prompt_tokens": tot_p,
        "total_completion_tokens": tot_c,
        "total_reasoning_tokens": tot_r,
        "total_tokens": tot_p + tot_c,
        "total_paid_equivalent_cost_usd": round(tot_cost, 6),
        "measured_cost_per_1000_kept_usd": round(per_1k, 4),
        "per_topic_ledger": [
            {
                "topic_query": r.topic_query,
                "resolved_senses": r.resolved_senses,
                "kept_count": len(r.kept_facts),
                "rejected_count": len(r.rejected_candidates),
                "prompt_tokens": r.total_prompt_tokens,
                "completion_tokens": r.total_completion_tokens,
                "reasoning_tokens": r.total_reasoning_tokens,
                "cost_usd": r.total_cost_usd,
            }
            for r in results
        ],
    }
    if out_path.name == "ten_topics.jsonl":
        summary_path = out_path.with_name("ten_topics_run_summary.json")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== MEASURED RUN SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
