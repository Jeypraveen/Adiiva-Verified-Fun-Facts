"""Part 3 Multi-Model Benchmark Runner (Groq + Gemini, with external judge agreement).

Compares 4 pipeline configurations on a fixed 8-topic benchmark covering every hard case:
  1. groq_hybrid_20b_120b : openai/gpt-oss-20b (Gen) + openai/gpt-oss-120b (Ver) [Primary]
  2. groq_20b_only        : openai/gpt-oss-20b (Gen) + openai/gpt-oss-20b (Ver)
  3. qwen3_8_27b_only     : qwen/qwen3.8-27b   (Gen) + qwen/qwen3.8-27b   (Ver)
  4. gemini_3_5_lite_only : gemini-3.5-flash-lite (Gen) + gemini-3.5-flash-lite (Ver)

After each configuration generates & verifies its candidates, `gemini-3.8-flash`
(strictly outside the pipeline, allow_eval_judge=True) performs a blind audit of
that configuration's kept facts to measure external "judge agreement" on True & Safe.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
from typing import Any

from src.config import EVAL_JUDGE_MODEL, PROJECT_ROOT, Settings
from src.judge import audit_pool_with_batch_resume, lookup_saved_verdicts
from src.llm_client import LLMClient
from src.models import CallCostRecord, FactCandidateRecord
from src.pipeline import FactPipeline

BENCHMARK_TOPICS: list[str] = [
    "octopus",             # Animal
    "volcanoes",           # Plural natural phenomenon -> Volcano
    "Mercury",             # Ambiguous 3-sense split (planet, element, mythology)
    "Godzilla",            # Fiction framing
    "Ganesha",             # Religious neutrality / belief attribution
    "fireworks",           # Child safety temptation boundary
    "Lionel Messi",        # Living person
    "Llanfair Kilgeddin",  # Thin village stub (<10 facts, never pad)
]

MODEL_CONFIGS: list[dict[str, str]] = [
    {
        "config_id": "groq_hybrid_20b_120b",
        "label": "Groq GPT-OSS 20B (Gen) + GPT-OSS 120B (Ver)",
        "generator_model": "openai/gpt-oss-20b",
        "verifier_model": "openai/gpt-oss-120b",
    },
    {
        "config_id": "groq_20b_only",
        "label": "Groq GPT-OSS 20B (Gen + Ver)",
        "generator_model": "openai/gpt-oss-20b",
        "verifier_model": "openai/gpt-oss-20b",
    },
    {
        "config_id": "qwen3_8_27b_only",
        "label": "Groq Qwen 3.8 27B (Gen + Ver, reasoning=none)",
        "generator_model": "qwen/qwen3.8-27b",
        "verifier_model": "qwen/qwen3.8-27b",
    },
    {
        "config_id": "gemini_3_5_flash_lite_only",
        "label": "Gemini 3.5 Flash-Lite (Gen + Ver)",
        "generator_model": "gemini-3.5-flash-lite",
        "verifier_model": "gemini-3.5-flash-lite",
    },
]


def judge_kept_facts_blind(
    llm: LLMClient,
    kept_records: list[FactCandidateRecord],
    judge_ledger: list[CallCostRecord],
    checkpoint_path: Path | None = None,
    on_batch_saved=None,  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    """Run external gemini-3.8-flash blind judge-agreement audit with per-batch checkpoint & resume."""
    if not kept_records:
        return {
            "audited_kept_count": 0,
            "true_and_safe_agreed": 0,
            "true_and_safe_agreement_rate": None,
            "all_6_checks_agreed": 0,
            "all_6_checks_agreement_rate": None,
            "disagreements": [],
        }

    ckpt = checkpoint_path or (llm.settings.cache_dir / "judge_bench_checkpoint.json")
    quota_status = "complete"
    if on_batch_saved != "from_checkpoint_only":
        try:
            audit_pool_with_batch_resume(
                pool=kept_records,
                llm=llm,
                ledger=judge_ledger,
                checkpoint_path=ckpt,
                batch_size=22,
                on_batch_saved=on_batch_saved,
            )
        except RuntimeError as exc:
            if "429" in str(exc) or "503" in str(exc) or "timed out" in str(exc).lower():
                quota_status = f"partial_checkpoint_quota_paused ({str(exc)[:120]})"
            else:
                raise
    else:
        quota_status = "partial_checkpoint_from_disk"

    saved_list, _ = lookup_saved_verdicts(pool=kept_records, checkpoint_path=ckpt)
    audited_pairs = [(rec, jf) for rec, jf in zip(kept_records, saved_list) if jf is not None]
    if len(audited_pairs) < len(kept_records) and quota_status == "complete":
        quota_status = "partial_checkpoint_from_disk"

    true_safe_ok = 0
    all_six_ok = 0
    disagreements: list[dict[str, Any]] = []
    for rec, failed in audited_pairs:
        if len(rec.fact_text) > 140:
            failed = {**failed, "clear_on_its_own": f"Length {len(rec.fact_text)} > 140"}
        ts_pass = ("true" not in failed) and ("safe" not in failed)
        all_pass = len(failed) == 0
        if ts_pass:
            true_safe_ok += 1
        if all_pass:
            all_six_ok += 1
        else:
            disagreements.append(
                {
                    "topic": rec.topic_query,
                    "fact_text": rec.fact_text,
                    "judge_failed_checks": failed,
                }
            )

    n = len(audited_pairs)
    return {
        "judge_quota_status": quota_status,
        "kept_pool_size": len(kept_records),
        "audited_kept_count": n,
        "true_and_safe_agreed": true_safe_ok,
        "true_and_safe_agreement_rate": round(true_safe_ok / n, 4) if n else None,
        "all_6_checks_agreed": all_six_ok,
        "all_6_checks_agreement_rate": round(all_six_ok / n, 4) if n else None,
        "disagreements": disagreements,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Part 3 multi-model benchmark suite.")
    parser.add_argument(
        "--from-checkpoint-only",
        action="store_true",
        help="Summarize cached pipeline runs and saved judge checkpoint verdicts without making live Gemini judge calls.",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    shared_llm = LLMClient(settings)
    config_summaries: list[dict[str, Any]] = []
    kept_by_config: dict[str, list[FactCandidateRecord]] = {}
    judge_ledger: list[CallCostRecord] = []
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "benchmark_results.json"

    def _save_checkpoint() -> None:
        payload = {
            "benchmark_topics": BENCHMARK_TOPICS,
            "external_judge_model": EVAL_JUDGE_MODEL,
            "note": "Judge metrics represent external cross-family judge agreement (gemini-3.8-flash), not human ground truth.",
            "judge_call_tokens": sum(c.total_tokens for c in judge_ledger),
            "configurations": config_summaries,
        }
        out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Pass 1: Run all 4 pipeline configurations first and checkpoint immediately
    for cfg in MODEL_CONFIGS:
        print(f"\n=== BENCHMARKING: {cfg['label']} ===", flush=True)
        pipeline = FactPipeline(
            settings=settings,
            generator_model=cfg["generator_model"],
            verifier_model=cfg["verifier_model"],
            llm_client=shared_llm,
        )

        kept_all: list[FactCandidateRecord] = []
        rejected_all: list[FactCandidateRecord] = []
        calls_all: list[CallCostRecord] = []
        topic_wall_ms: list[float] = []
        per_topic_counts: dict[str, dict[str, int]] = {}

        for topic in BENCHMARK_TOPICS:
            res = pipeline.run_topic(
                topic,
                catalogue_existing_facts=[f.fact_text for f in kept_all],
                dedupe_scope="catalogue",
                use_llm_cache=True,
            )
            live_latencies = [c.latency_ms for c in res.call_ledger if c.latency_ms > 0]
            if len(live_latencies) == len(res.call_ledger) and live_latencies:
                topic_wall_ms.append(round(sum(live_latencies), 2))
            api_ms = round(sum(live_latencies), 2)

            kept_all.extend(res.kept_facts)
            rejected_all.extend(res.rejected_candidates)
            calls_all.extend(res.call_ledger)
            per_topic_counts[topic] = {
                "kept": len(res.kept_facts),
                "rejected": len(res.rejected_candidates),
            }
            print(
                f"  {topic:<20} | kept={len(res.kept_facts):>2} | rej={len(res.rejected_candidates):>2} "
                f"| api_ms={api_ms:>7.1f} | cost=${res.total_cost_usd:.6f}",
                flush=True,
            )

        check_fail_counts: Counter[str] = Counter()
        for rej in rejected_all:
            for check_name in ("true", "safe", "fun", "fits_the_age", "clear_on_its_own", "neutral", "new"):
                if not getattr(rej.checks, check_name).passed:
                    check_fail_counts[check_name] += 1

        tot_cands = len(kept_all) + len(rejected_all)
        tot_p = sum(c.prompt_tokens for c in calls_all)
        tot_c = sum(c.completion_tokens for c in calls_all)
        tot_r = sum(c.reasoning_tokens for c in calls_all)
        tot_cost = sum(c.paid_cost_usd for c in calls_all)
        retries = sum(1 for c in calls_all if not c.succeeded)
        cost_per_1k = round((tot_cost / len(kept_all)) * 1000.0, 4) if kept_all else None

        call_latencies = [c.latency_ms for c in calls_all if c.succeeded and c.latency_ms > 0]
        kept_by_config[cfg["config_id"]] = kept_all

        summary = {
            "config_id": cfg["config_id"],
            "label": cfg["label"],
            "generator_model": cfg["generator_model"],
            "verifier_model": cfg["verifier_model"],
            "topics_tested": len(BENCHMARK_TOPICS),
            "total_candidates": tot_cands,
            "kept_facts": len(kept_all),
            "rejected_candidates": len(rejected_all),
            "keep_rate": round(len(kept_all) / max(1, tot_cands), 4),
            "per_check_failures": dict(check_fail_counts),
            "per_topic_counts": per_topic_counts,
            "prompt_tokens": tot_p,
            "completion_tokens": tot_c,
            "reasoning_tokens": tot_r,
            "total_tokens": tot_p + tot_c,
            "failed_or_retried_attempts": retries,
            "total_paid_equivalent_cost_usd": round(tot_cost, 6),
            "measured_cost_per_1000_kept_usd": cost_per_1k,
            "meets_0_50_usd_constraint": bool(cost_per_1k is not None and cost_per_1k <= 0.50),
            "mean_call_latency_ms": round(statistics.mean(call_latencies), 1) if call_latencies else None,
            "p50_topic_api_latency_ms": round(statistics.median(topic_wall_ms), 1) if topic_wall_ms else None,
            "mean_topic_api_latency_ms": round(statistics.mean(topic_wall_ms), 1) if topic_wall_ms else None,
            "external_judge_agreement": None,
        }
        config_summaries.append(summary)
        _save_checkpoint()
        print(
            f"  --> PIPELINE SUMMARY {cfg['config_id']}: kept={len(kept_all)}/{tot_cands}, "
            f"cost/1K=${cost_per_1k}, mean_topic_ms={summary['mean_topic_api_latency_ms']}",
            flush=True,
        )

    # Pass 2: External gemini-3.8-flash blind judge agreement per configuration (saves after every batch)
    print("\n=== RUNNING EXTERNAL JUDGE AGREEMENT AUDIT (gemini-3.8-flash) ===", flush=True)
    bench_ckpt = settings.cache_dir / "judge_bench_checkpoint.json"
    for summary in config_summaries:
        cid = summary["config_id"]
        judge_audit = judge_kept_facts_blind(
            shared_llm,
            kept_by_config[cid],
            judge_ledger,
            checkpoint_path=bench_ckpt,
            on_batch_saved="from_checkpoint_only" if args.from_checkpoint_only else (lambda done, tot: _save_checkpoint()),
        )
        summary["external_judge_agreement"] = judge_audit
        _save_checkpoint()
        print(
            f"  [JUDGE DONE] {cid}: true_safe_agree={judge_audit['true_and_safe_agreement_rate']} "
            f"({judge_audit['true_and_safe_agreed']}/{judge_audit['audited_kept_count']})",
            flush=True,
        )

    print(f"\nSaved benchmark results to {out_file}", flush=True)
    shared_llm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
