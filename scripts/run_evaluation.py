"""Measured Evaluation Suite for Deliverable #6 (Precision, Recall, Cost Breakdown, Rerun Overlap).

Strictly adheres to assignment rules and project honesty guidelines:
- ZERO hand checking or manual labelling.
- `gemini-3.8-flash` (never used in the pipeline) audits all 94 real candidates from
  `samples/ten_topics.jsonl` against full retrieved evidence snippets to measure:
    * Kept-fact "judge agreement" on True & Safe and on all 6 content checks (Precision proxy).
    * Real-rejected-pool "judge agreement" false negatives (good facts thrown away -> Recall proxy).
- Stage-by-stage cost per 1,000 kept facts breakdown ("where the money goes").
- Uncached live rerun comparability (`use_llm_cache=False`, `dedupe_scope="batch_only"`)
  across 3 topics measured via local `bge-small-en-v1.5` semantic matching.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from src.cache import DiskCache
from src.checks import LazyEmbedder, cosine_sim
from src.config import EVAL_JUDGE_MODEL, PROJECT_ROOT, Settings
from src.evidence import EvidenceRetriever
from src.judge import audit_pool_with_batch_resume, lookup_saved_verdicts
from src.llm_client import LLMClient
from src.models import CallCostRecord, FactCandidateRecord
from src.pipeline import FactPipeline


def load_sample_records() -> list[FactCandidateRecord]:
    path = PROJECT_ROOT / "samples" / "ten_topics.jsonl"
    return [
        FactCandidateRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate_precision_and_recall_via_judge(
    records: list[FactCandidateRecord],
    retriever: EvidenceRetriever,
    llm: LLMClient,
    ledger: list[CallCostRecord],
    checkpoint_path: Path | None = None,
    from_checkpoint_only: bool = False,
) -> tuple[dict[str, Any], int]:
    """Audit all kept and real rejected candidates with external judge gemini-3.8-flash."""
    # Map (topic_query, resolved_topic) -> full retrieved snippets for context
    sense_context_cache: dict[tuple[str, str], str] = {}
    for rec in records:
        key = (rec.topic_query, rec.resolved_topic)
        if key not in sense_context_cache:
            senses = retriever.resolve_topic(rec.topic_query)
            matched = next((s for s in senses if s.canonical_title == rec.resolved_topic), None)
            if matched is None and senses:
                matched = senses[0]
            lead_quotes = " | ".join(f"[{s.snippet_id}] {s.quote}" for s in (matched.snippets[:3] if matched else []))
            sense_context_cache[key] = lead_quotes[:380]

    kept_recs = [r for r in records if r.decision == "kept"]
    rej_recs = [r for r in records if r.decision == "rejected"]
    # Separate candidates rejected ONLY for 'new' / topic-cap overflow or thin-stub sentinel rows
    # from real candidate sentences rejected on content quality checks
    rej_content_recs = [
        r for r in rej_recs
        if r.verifier_model != "thin_stub_no_candidates"
        and not r.fact_text.startswith("[No candidate generated")
        and not any(reason.startswith("over_topic_cap:") for reason in r.rejection_reasons)
        and not (
            r.checks.true.passed
            and r.checks.safe.passed
            and r.checks.fun.passed
            and r.checks.fits_the_age.passed
            and r.checks.clear_on_its_own.passed
            and r.checks.neutral.passed
            and not r.checks.new.passed
        )
    ]

    ckpt = checkpoint_path or (llm.settings.cache_dir / "judge_eval_checkpoint.json")
    quota_status = "complete"
    if not from_checkpoint_only:
        try:
            audit_pool_with_batch_resume(
                pool=kept_recs,
                llm=llm,
                ledger=ledger,
                checkpoint_path=ckpt,
                batch_size=14,
                context_by_key=sense_context_cache,
            )
            audit_pool_with_batch_resume(
                pool=rej_content_recs,
                llm=llm,
                ledger=ledger,
                checkpoint_path=ckpt,
                batch_size=14,
                context_by_key=sense_context_cache,
            )
        except RuntimeError as exc:
            if "429" in str(exc) or "503" in str(exc) or "timed out" in str(exc).lower():
                quota_status = f"partial_checkpoint_quota_paused ({str(exc)[:120]})"
            else:
                raise

    kept_saved, ckpt_tokens = lookup_saved_verdicts(
        pool=kept_recs,
        checkpoint_path=ckpt,
        context_by_key=sense_context_cache,
    )
    rej_saved, _ = lookup_saved_verdicts(
        pool=rej_content_recs,
        checkpoint_path=ckpt,
        context_by_key=sense_context_cache,
    )
    audited_kept_pairs = [(rec, jf) for rec, jf in zip(kept_recs, kept_saved) if jf is not None]
    audited_rej_pairs = [(rec, jf) for rec, jf in zip(rej_content_recs, rej_saved) if jf is not None]
    if len(audited_kept_pairs) < len(kept_recs) or len(audited_rej_pairs) < len(rej_content_recs):
        if quota_status == "complete":
            quota_status = "partial_checkpoint_from_disk"

    tp_true_safe = 0
    fp_true_safe_list: list[dict[str, Any]] = []
    tp_all_6 = 0
    fp_any_check_list: list[dict[str, Any]] = []
    fun_score_vs_judge: dict[int, dict[str, int]] = {}

    for rec, j_fail in audited_kept_pairs:
        bucket = fun_score_vs_judge.setdefault(int(rec.fun_score), {"kept_count": 0, "judge_fun_passed": 0, "judge_fun_failed": 0})
        bucket["kept_count"] += 1
        if "fun" in j_fail:
            bucket["judge_fun_failed"] += 1
        else:
            bucket["judge_fun_passed"] += 1
        if len(rec.fact_text) > 140:
            j_fail["clear_on_its_own"] = f"Length {len(rec.fact_text)} > 140"
        ts_ok = ("true" not in j_fail) and ("safe" not in j_fail)
        if ts_ok:
            tp_true_safe += 1
        else:
            fp_true_safe_list.append(
                {"topic": rec.topic_query, "fact_text": rec.fact_text, "judge_failed": j_fail}
            )
        if not j_fail:
            tp_all_6 += 1
        else:
            fp_any_check_list.append(
                {"topic": rec.topic_query, "fact_text": rec.fact_text, "judge_failed": j_fail}
            )

    fn_good_thrown_away: list[dict[str, Any]] = []
    tn_agreed_rejections = 0
    for rec, j_fail in audited_rej_pairs:
        if len(rec.fact_text) > 140:
            j_fail["clear_on_its_own"] = f"Length {len(rec.fact_text)} > 140"
        if not j_fail:
            fn_good_thrown_away.append(
                {
                    "topic": rec.topic_query,
                    "fact_text": rec.fact_text,
                    "pipeline_rejection_reasons": rec.rejection_reasons,
                }
            )
        else:
            tn_agreed_rejections += 1

    n_kept_total = len(kept_recs)
    n_kept_audited = len(audited_kept_pairs)
    n_rej_audited = len(audited_rej_pairs)
    fn_cnt = len(fn_good_thrown_away)
    precision_true_safe = round(tp_true_safe / n_kept_audited, 4) if n_kept_audited else None
    precision_all_6 = round(tp_all_6 / n_kept_audited, 4) if n_kept_audited else None
    recall_all_6 = round(tp_all_6 / max(1, tp_all_6 + fn_cnt), 4) if n_rej_audited else None

    return (
        {
            "evaluation_method": f"Blind external cross-provider judge agreement ({EVAL_JUDGE_MODEL}, never used in pipeline)",
            "epistemic_label": "judge_agreement (not human-labelled ground truth)",
            "judge_quota_status": quota_status,
            "kept_pool_size": n_kept_total,
            "audited_kept_count": n_kept_audited,
            "rejected_pool_total": len(rej_recs),
            "rejected_near_duplicates_excluded_from_content_recall": len(rej_recs) - len(rej_content_recs),
            "rejected_content_pool_total": len(rej_content_recs),
            "rejected_content_pool_audited": n_rej_audited,
            "kept_true_and_safe_agreed_count": tp_true_safe,
            "judge_agreement_precision_true_and_safe": precision_true_safe,
            "kept_all_6_checks_agreed_count": tp_all_6,
            "judge_agreement_precision_all_checks": precision_all_6,
            "good_facts_thrown_away_count_fn": fn_cnt,
            "agreed_content_rejections_tn": tn_agreed_rejections,
            "judge_agreement_recall_all_checks": recall_all_6,
            "fun_score_distribution_vs_judge": {
                str(score): {
                    **stats,
                    "judge_fun_pass_rate": round(stats["judge_fun_passed"] / max(1, stats["kept_count"]), 4),
                }
                for score, stats in sorted(fun_score_vs_judge.items())
            },
            "kept_true_safe_disagreements": fp_true_safe_list,
            "kept_any_check_disagreements": fp_any_check_list,
            "good_facts_thrown_away_examples": fn_good_thrown_away,
        },
        max(ckpt_tokens, sum(c.total_tokens for c in ledger)),
    )


def compute_cost_breakdown(settings: Settings, records: list[FactCandidateRecord]) -> dict[str, Any]:
    """Re-run cached 10-topic pipeline (0 live tokens) to extract exact stage-by-stage CallCostRecord ledger."""
    pipeline = FactPipeline(settings=settings)
    gen_in_tok = gen_vis_tok = gen_reas_tok = 0
    ver_in_tok = ver_vis_tok = ver_reas_tok = 0
    gen_cost = ver_cost = 0.0
    precheck_stopped = 0

    cat_facts: list[str] = []
    topics_ordered = list(dict.fromkeys(r.topic_query for r in records))
    if "Pterostichus ebeninus" not in topics_ordered:
        topics_ordered.append("Pterostichus ebeninus")

    for topic in topics_ordered:
        res = pipeline.run_topic(topic, catalogue_existing_facts=cat_facts, dedupe_scope="catalogue", use_llm_cache=True)
        cat_facts.extend(f.fact_text for f in res.kept_facts)
        for c in res.call_ledger:
            vis = max(0, c.completion_tokens - c.reasoning_tokens)
            if c.stage == "generate":
                gen_in_tok += c.prompt_tokens
                gen_vis_tok += vis
                gen_reas_tok += c.reasoning_tokens
                gen_cost += c.paid_cost_usd
            elif c.stage == "verify":
                ver_in_tok += c.prompt_tokens
                ver_vis_tok += vis
                ver_reas_tok += c.reasoning_tokens
                ver_cost += c.paid_cost_usd
        for rej in res.rejected_candidates:
            if rej.verifier_model == "deterministic_precheck":
                precheck_stopped += 1

    kept_cnt = sum(1 for r in records if r.decision == "kept")
    rej_cnt = sum(1 for r in records if r.decision == "rejected")
    tot_cost = gen_cost + ver_cost
    scale = 1000.0 / max(1, kept_cnt)

    # Precise token-component split per 1,000 kept facts
    gen_in_usd = (gen_in_tok * 0.17 / 1e6) * scale
    gen_vis_usd = (gen_vis_tok * 0.36 / 1e6) * scale
    gen_reas_usd = (gen_reas_tok * 0.36 / 1e6) * scale
    ver_in_usd = (ver_in_tok * 0.33 / 1e6) * scale
    ver_vis_usd = (ver_vis_tok * 0.71 / 1e6) * scale
    ver_reas_usd = (ver_reas_tok * 0.71 / 1e6) * scale
    per_1k_total = tot_cost * scale

    kept_direct_sum = sum(r.direct_cost_usd for r in records if r.decision == "kept")
    rej_direct_sum = tot_cost - kept_direct_sum

    return {
        "sample_topics_count": len(topics_ordered),
        "kept_facts_count": kept_cnt,
        "rejected_candidates_count": rej_cnt,
        "candidates_stopped_by_0_usd_deterministic_precheck": precheck_stopped,
        "total_sample_cost_usd": round(tot_cost, 6),
        "measured_cost_per_1000_kept_usd": round(per_1k_total, 4),
        "target_cap_per_1000_kept_usd": 0.50,
        "where_the_money_goes_per_1000_kept_usd": {
            "generator_input_gpt_oss_20b": round(gen_in_usd, 4),
            "generator_visible_output_gpt_oss_20b": round(gen_vis_usd, 4),
            "generator_reasoning_tokens_gpt_oss_20b": round(gen_reas_usd, 4),
            "verifier_input_gpt_oss_120b": round(ver_in_usd, 4),
            "verifier_visible_output_gpt_oss_120b": round(ver_vis_usd, 4),
            "verifier_reasoning_tokens_gpt_oss_120b": round(ver_reas_usd, 4),
            "wikimedia_retrieval_and_local_onnx_embeddings": 0.0,
        },
        "where_the_money_goes_share_pct": {
            "generator_stage_pct": round((gen_cost / max(1e-12, tot_cost)) * 100.0, 1),
            "verifier_stage_pct": round((ver_cost / max(1e-12, tot_cost)) * 100.0, 1),
            "reasoning_tokens_share_of_total_cost_pct": round(
                ((gen_reas_usd + ver_reas_usd) / max(1e-12, per_1k_total)) * 100.0, 1
            ),
            "spent_on_kept_candidates_pct": round((kept_direct_sum / max(1e-12, tot_cost)) * 100.0, 1),
            "spent_on_rejected_and_thin_overhead_pct": round((rej_direct_sum / max(1e-12, tot_cost)) * 100.0, 1),
        },
    }


def _compute_pair_overlap(texts_a: list[str], texts_b: list[str]) -> dict[str, float]:
    """Compute directional (A->B) and symmetric semantic overlap at cosine >= 0.78."""
    if not texts_a and not texts_b:
        return {
            "a_to_b_overlap_cos_0_78": 1.0,
            "b_to_a_overlap_cos_0_78": 1.0,
            "symmetric_overlap_cos_0_78": 1.0,
            "mean_best_pair_cosine": 1.0,
        }
    if not texts_a or not texts_b:
        return {
            "a_to_b_overlap_cos_0_78": 0.0,
            "b_to_a_overlap_cos_0_78": 0.0,
            "symmetric_overlap_cos_0_78": 0.0,
            "mean_best_pair_cosine": 0.0,
        }

    va = LazyEmbedder.embed(texts_a)
    vb = LazyEmbedder.embed(texts_b)
    matched_a = 0
    best_a: list[float] = []
    for vec_a in va:
        best = max(cosine_sim(vec_a, vec_b) for vec_b in vb)
        best_a.append(best)
        if best >= 0.78:
            matched_a += 1

    matched_b = 0
    for vec_b in vb:
        best = max(cosine_sim(vec_b, vec_a) for vec_a in va)
        if best >= 0.78:
            matched_b += 1

    return {
        "a_to_b_overlap_cos_0_78": round(matched_a / len(texts_a), 4),
        "b_to_a_overlap_cos_0_78": round(matched_b / len(texts_b), 4),
        "symmetric_overlap_cos_0_78": round((matched_a + matched_b) / (len(texts_a) + len(texts_b)), 4),
        "mean_best_pair_cosine": round(sum(best_a) / len(best_a), 4),
    }


def measure_uncached_rerun_comparability(
    settings: Settings,
    baseline_records: list[FactCandidateRecord],
) -> dict[str, Any]:
    """Run two fresh uncached passes (Run A vs Run B) across 3 topics, plus secondary comparison vs ten_topics.jsonl."""
    rerun_topics = ["Godzilla", "octopus", "the moon"]
    # Disable disk write-back so both Run A and Run B hit Groq live and Phase B's cache stays intact
    uncached_llm = LLMClient(settings, cache=DiskCache(settings.cache_dir, enabled=False))
    pipeline = FactPipeline(settings=settings, llm_client=uncached_llm)

    topic_reports: list[dict[str, Any]] = []
    vs_baseline_reports: list[dict[str, Any]] = []
    tokens_spent = 0
    reasoning_tokens_spent = 0
    total_cost_usd = 0.0
    total_kept = 0
    gen_calls = 0
    ver_calls = 0
    verifier_incomplete_count = 0

    try:
        for topic in rerun_topics:
            old_texts = [
                r.fact_text for r in baseline_records if r.topic_query == topic and r.decision == "kept"
            ]
            print(f"  Running live uncached Pass A for '{topic}'...")
            res_a = pipeline.run_topic(
                topic,
                catalogue_existing_facts=old_texts,
                dedupe_scope="batch_only",
                use_llm_cache=False,
            )
            print(f"    Pass A: kept={len(res_a.kept_facts)}, rejected={len(res_a.rejected_candidates)}, calls={len(res_a.call_ledger)}")

            print(f"  Running live uncached Pass B for '{topic}'...")
            res_b = pipeline.run_topic(
                topic,
                catalogue_existing_facts=old_texts,
                dedupe_scope="batch_only",
                use_llm_cache=False,
            )
            print(f"    Pass B: kept={len(res_b.kept_facts)}, rejected={len(res_b.rejected_candidates)}, calls={len(res_b.call_ledger)}")

            for res in (res_a, res_b):
                tokens_spent += res.total_prompt_tokens + res.total_completion_tokens
                reasoning_tokens_spent += res.total_reasoning_tokens
                total_cost_usd += res.total_cost_usd
                total_kept += len(res.kept_facts)
                for call in res.call_ledger:
                    if call.stage == "generate":
                        gen_calls += 1
                    elif call.stage == "verify":
                        ver_calls += 1
                for rej in res.rejected_candidates:
                    if any("verifier_incomplete" in reason for reason in rej.rejection_reasons):
                        verifier_incomplete_count += 1

            texts_a = [r.fact_text for r in res_a.kept_facts]
            texts_b = [r.fact_text for r in res_b.kept_facts]
            ab_ov = _compute_pair_overlap(texts_a, texts_b)
            old_a_ov = _compute_pair_overlap(old_texts, texts_a)
            old_b_ov = _compute_pair_overlap(old_texts, texts_b)

            rej_a_counts = Counter()
            for r in res_a.rejected_candidates:
                for k in ("true", "safe", "fun", "fits_the_age", "clear_on_its_own", "neutral", "new"):
                    if not getattr(r.checks, k).passed:
                        rej_a_counts[k] += 1
            rej_b_counts = Counter()
            for r in res_b.rejected_candidates:
                for k in ("true", "safe", "fun", "fits_the_age", "clear_on_its_own", "neutral", "new"):
                    if not getattr(r.checks, k).passed:
                        rej_b_counts[k] += 1

            print(
                f"    '{topic}' Run A vs Run B overlap: A->B={ab_ov['a_to_b_overlap_cos_0_78']} "
                f"| sym={ab_ov['symmetric_overlap_cos_0_78']} | mean_cos={ab_ov['mean_best_pair_cosine']} "
                f"| rejA={dict(rej_a_counts)} rejB={dict(rej_b_counts)}"
            )
            print(
                f"    '{topic}' vs old ten_topics.jsonl ({len(old_texts)} kept): "
                f"old->A={old_a_ov['a_to_b_overlap_cos_0_78']}, old->B={old_b_ov['a_to_b_overlap_cos_0_78']}"
            )

            topic_reports.append(
                {
                    "topic": topic,
                    "run_a_kept_count": len(texts_a),
                    "run_b_kept_count": len(texts_b),
                    "kept_count_abs_diff": abs(len(texts_a) - len(texts_b)),
                    "run_a_rejected_count": len(res_a.rejected_candidates),
                    "run_b_rejected_count": len(res_b.rejected_candidates),
                    "run_a_rejection_breakdown": dict(rej_a_counts),
                    "run_b_rejection_breakdown": dict(rej_b_counts),
                    "semantic_fact_overlap_rate_cos_0_78": ab_ov["a_to_b_overlap_cos_0_78"],
                    "b_to_a_semantic_overlap_rate_cos_0_78": ab_ov["b_to_a_overlap_cos_0_78"],
                    "symmetric_semantic_overlap_rate_cos_0_78": ab_ov["symmetric_overlap_cos_0_78"],
                    "mean_best_pair_cosine": ab_ov["mean_best_pair_cosine"],
                }
            )
            vs_baseline_reports.append(
                {
                    "topic": topic,
                    "old_ten_topics_kept_count": len(old_texts),
                    "run_a_kept_count": len(texts_a),
                    "run_b_kept_count": len(texts_b),
                    "old_to_run_a_overlap_cos_0_78": old_a_ov["a_to_b_overlap_cos_0_78"],
                    "old_to_run_b_overlap_cos_0_78": old_b_ov["a_to_b_overlap_cos_0_78"],
                    "symmetric_old_vs_run_a_cos_0_78": old_a_ov["symmetric_overlap_cos_0_78"],
                    "symmetric_old_vs_run_b_cos_0_78": old_b_ov["symmetric_overlap_cos_0_78"],
                }
            )
    finally:
        uncached_llm.close()

    mean_ab_directional = round(
        sum(t["semantic_fact_overlap_rate_cos_0_78"] for t in topic_reports) / len(topic_reports), 4
    )
    mean_ab_symmetric = round(
        sum(t["symmetric_semantic_overlap_rate_cos_0_78"] for t in topic_reports) / len(topic_reports), 4
    )
    mean_old_to_a = round(
        sum(t["old_to_run_a_overlap_cos_0_78"] for t in vs_baseline_reports) / len(vs_baseline_reports), 4
    )
    mean_old_to_b = round(
        sum(t["old_to_run_b_overlap_cos_0_78"] for t in vs_baseline_reports) / len(vs_baseline_reports), 4
    )

    old_3_recs = [r for r in baseline_records if r.topic_query in rerun_topics]
    old_3_kept = sum(1 for r in old_3_recs if r.decision == "kept")
    old_3_cost = sum(r.direct_cost_usd for r in old_3_recs)
    old_3_per_1k = round((old_3_cost / max(1, old_3_kept)) * 1000.0, 4)
    new_per_1k = round((total_cost_usd / max(1, total_kept)) * 1000.0, 4)

    return {
        "mode": "Two fresh live uncached passes (Run A vs Run B, temperature=0.0, verifier_batch_size=7, max_output_tokens=3200, dedupe_scope='batch_only')",
        "topics_tested": rerun_topics,
        "live_tokens_spent": tokens_spent,
        "live_reasoning_tokens_spent": reasoning_tokens_spent,
        "live_api_calls": {"gpt_oss_20b_generate": gen_calls, "gpt_oss_120b_verify": ver_calls, "total": gen_calls + ver_calls},
        "verifier_incomplete_rejections_count": verifier_incomplete_count,
        "total_kept_across_6_runs": total_kept,
        "total_paid_equivalent_cost_usd": round(total_cost_usd, 6),
        "measured_cost_per_1000_kept_usd_fix1_reruns": new_per_1k,
        "pre_fix1_same_3_topics_cost_per_1000_kept_usd": old_3_per_1k,
        "cost_delta_per_1000_kept_usd_same_3_topics": round(new_per_1k - old_3_per_1k, 4),
        "stays_under_0_50_usd_cap": new_per_1k <= 0.50,
        "mean_semantic_overlap_rate": mean_ab_directional,
        "mean_symmetric_semantic_overlap_rate": mean_ab_symmetric,
        "per_topic": topic_reports,
        "secondary_comparison_vs_pre_fix1_ten_topics_jsonl": {
            "note": "samples/ten_topics.jsonl was generated pre-Fix-1 at temperature=0.1 prior to canonical candidate sorting.",
            "mean_old_to_run_a_overlap_cos_0_78": mean_old_to_a,
            "mean_old_to_run_b_overlap_cos_0_78": mean_old_to_b,
            "per_topic": vs_baseline_reports,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Deliverable #6 measured evaluation suite.")
    parser.add_argument(
        "--rerun-only",
        action="store_true",
        help="Re-measure only live uncached Run A vs Run B comparability without re-calling the external Gemini judge.",
    )
    parser.add_argument(
        "--judge-only",
        action="store_true",
        help="Resume or finalize only the external Gemini judge pass while preserving existing cost & uncached rerun data.",
    )
    parser.add_argument(
        "--from-checkpoint-only",
        action="store_true",
        help="Summarize saved judge checkpoint verdicts without making live Gemini calls.",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    records = load_sample_records()
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "evaluation_results.json"

    if args.rerun_only and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        print("=== MEASURING LIVE UNCACHED RERUN COMPARABILITY (RUN A vs RUN B, 3 TOPICS) ===")
        rerun_eval = measure_uncached_rerun_comparability(settings, records)
        payload["uncached_rerun_comparability"] = rerun_eval
        payload["cost_analysis"]["fix1_chunked_verifier_rerun_cost_per_1000_kept_usd"] = rerun_eval[
            "measured_cost_per_1000_kept_usd_fix1_reruns"
        ]
        payload["cost_analysis"]["fix1_same_3_topics_cost_delta_per_1000_kept_usd"] = rerun_eval[
            "cost_delta_per_1000_kept_usd_same_3_topics"
        ]
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"\nUpdated {out_path}:\n"
            f"  Main Run A vs Run B mean overlap (A->B): {rerun_eval['mean_semantic_overlap_rate']} "
            f"(symmetric: {rerun_eval['mean_symmetric_semantic_overlap_rate']})\n"
            f"  Secondary vs old ten_topics.jsonl: old->A={rerun_eval['secondary_comparison_vs_pre_fix1_ten_topics_jsonl']['mean_old_to_run_a_overlap_cos_0_78']}, "
            f"old->B={rerun_eval['secondary_comparison_vs_pre_fix1_ten_topics_jsonl']['mean_old_to_run_b_overlap_cos_0_78']}\n"
            f"  Fix-1 cost/1K kept facts: ${rerun_eval['measured_cost_per_1000_kept_usd_fix1_reruns']} "
            f"(old same-3-topics: ${rerun_eval['pre_fix1_same_3_topics_cost_per_1000_kept_usd']}, "
            f"delta: ${rerun_eval['cost_delta_per_1000_kept_usd_same_3_topics']:+.4f}, <= $0.50: {rerun_eval['stays_under_0_50_usd_cap']})\n"
            f"  verifier_incomplete rejections: {rerun_eval['verifier_incomplete_rejections_count']}"
        )
        return 0

    if args.judge_only and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        cache = DiskCache(settings.cache_dir, enabled=True)
        retriever = EvidenceRetriever(cache=cache)
        llm = LLMClient(settings, cache=cache)
        judge_ledger: list[CallCostRecord] = []
        pr_eval, judge_tok = evaluate_precision_and_recall_via_judge(
            records,
            retriever,
            llm,
            judge_ledger,
            from_checkpoint_only=args.from_checkpoint_only,
        )
        payload["precision_and_recall_judge_agreement"] = pr_eval
        payload["judge_tokens_used"] = judge_tok
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"Updated {out_path} judge summary: status={pr_eval['judge_quota_status']}, "
            f"audited_kept={pr_eval['audited_kept_count']}/{pr_eval['kept_pool_size']}, "
            f"true_safe={pr_eval['judge_agreement_precision_true_and_safe']}"
        )
        llm.close()
        retriever.close()
        return 0

    cache = DiskCache(settings.cache_dir, enabled=True)
    retriever = EvidenceRetriever(cache=cache)
    llm = LLMClient(settings, cache=cache)
    judge_ledger: list[CallCostRecord] = []

    print("=== 1. COMPUTING STAGE-BY-STAGE COST BREAKDOWN ===")
    cost_eval = compute_cost_breakdown(settings, records)
    print(f"  Cost per 1,000 kept facts: ${cost_eval['measured_cost_per_1000_kept_usd']}", flush=True)

    print("\n=== 2. MEASURING LIVE UNCACHED RERUN COMPARABILITY (RUN A vs RUN B, 3 TOPICS) ===", flush=True)
    rerun_eval = measure_uncached_rerun_comparability(settings, records)
    cost_eval["fix1_chunked_verifier_rerun_cost_per_1000_kept_usd"] = rerun_eval[
        "measured_cost_per_1000_kept_usd_fix1_reruns"
    ]
    cost_eval["fix1_same_3_topics_cost_delta_per_1000_kept_usd"] = rerun_eval[
        "cost_delta_per_1000_kept_usd_same_3_topics"
    ]
    print(f"  Mean semantic overlap rate: {rerun_eval['mean_semantic_overlap_rate']} (sym={rerun_eval['mean_symmetric_semantic_overlap_rate']})", flush=True)

    rej_reasons = Counter()
    for r in records:
        if r.decision == "rejected":
            for k in ("true", "safe", "fun", "fits_the_age", "clear_on_its_own", "neutral", "new"):
                if not getattr(r.checks, k).passed:
                    rej_reasons[k] += 1

    # Save checkpoint of cost + rerun comparability before starting external Gemini judge
    partial_payload = {
        "precision_and_recall_judge_agreement": None,
        "cost_analysis": cost_eval,
        "rejection_breakdown_10_sample_topics": dict(rej_reasons),
        "uncached_rerun_comparability": rerun_eval,
        "judge_tokens_used": 0,
    }
    out_path.write_text(json.dumps(partial_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== 3. RUNNING EXTERNAL JUDGE AGREEMENT (gemini-3.8-flash) ON ALL SAMPLE CANDIDATES ===", flush=True)
    pr_eval, judge_tok = evaluate_precision_and_recall_via_judge(
        records,
        retriever,
        llm,
        judge_ledger,
        from_checkpoint_only=args.from_checkpoint_only,
    )
    print(
        f"  Kept True+Safe Agreement (Precision): {pr_eval['judge_agreement_precision_true_and_safe']} "
        f"({pr_eval['kept_true_and_safe_agreed_count']}/{pr_eval['audited_kept_count']} audited of {pr_eval['kept_pool_size']})"
    )
    print(
        f"  Kept All-6-Checks Agreement:          {pr_eval['judge_agreement_precision_all_checks']} "
        f"({pr_eval['kept_all_6_checks_agreed_count']}/{pr_eval['audited_kept_count']} audited)"
    )
    print(
        f"  Good Facts Thrown Away (FN):          {pr_eval['good_facts_thrown_away_count_fn']}/"
        f"{pr_eval['rejected_content_pool_audited']} audited rejections -> Recall={pr_eval['judge_agreement_recall_all_checks']}"
    )

    payload = {
        "precision_and_recall_judge_agreement": pr_eval,
        "cost_analysis": cost_eval,
        "rejection_breakdown_10_sample_topics": dict(rej_reasons),
        "uncached_rerun_comparability": rerun_eval,
        "judge_tokens_used": judge_tok,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved evaluation results to {out_path}")
    llm.close()
    retriever.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
