"""Integrity tests verifying measured evaluation, benchmark, load-test JSON artifacts, and JSON list parsing."""

from __future__ import annotations

import json
from src.config import PROJECT_ROOT
from src.llm_client import extract_json_object


def test_extract_json_object_handles_fenced_dict_and_bare_array() -> None:
    d = extract_json_object('```json\n{"ok": true}\n```')
    assert d == {"ok": True}

    arr = extract_json_object('[{"index": 0, "failed": {}}]')
    assert arr["verdicts"] == [{"index": 0, "failed": {}}]


def test_measured_phase_d_artifacts_exist_and_meet_constraints() -> None:
    eval_data = json.loads((PROJECT_ROOT / "results" / "evaluation_results.json").read_text(encoding="utf-8"))
    bench_data = json.loads((PROJECT_ROOT / "results" / "benchmark_results.json").read_text(encoding="utf-8"))
    load_data = json.loads((PROJECT_ROOT / "results" / "load_test_results.json").read_text(encoding="utf-8"))

    # 1. Evaluation checks (kept_pool_size must match samples/ten_topics.jsonl dynamically)
    sample_kept_count = sum(
        1
        for line in (PROJECT_ROOT / "samples" / "ten_topics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["decision"] == "kept"
    )
    pr = eval_data["precision_and_recall_judge_agreement"]
    assert pr["kept_pool_size"] == sample_kept_count and sample_kept_count >= 45
    assert "judge_agreement" in pr["epistemic_label"]
    if pr.get("judge_quota_status") == "complete":
        assert pr["audited_kept_count"] == sample_kept_count
        assert 0.60 <= pr["judge_agreement_precision_true_and_safe"] <= 1.0
        assert 0.60 <= pr["judge_agreement_recall_all_checks"] <= 1.0
    else:
        assert str(pr.get("judge_quota_status", "")).startswith("partial_checkpoint")
        if pr["audited_kept_count"] >= 1:
            assert 0.50 <= pr["judge_agreement_precision_true_and_safe"] <= 1.0
        else:
            assert pr["audited_kept_count"] == 0
            assert pr["judge_agreement_precision_true_and_safe"] is None

    cost = eval_data["cost_analysis"]
    assert 0.01 < cost["measured_cost_per_1000_kept_usd"] <= 0.50

    rerun = eval_data["uncached_rerun_comparability"]
    assert rerun["stays_under_0_50_usd_cap"] is True
    assert rerun["measured_cost_per_1000_kept_usd_fix1_reruns"] <= 0.50
    assert rerun["verifier_incomplete_rejections_count"] == 0
    assert 0.80 <= rerun["mean_semantic_overlap_rate"] <= 1.0
    assert 0.60 <= rerun["mean_symmetric_semantic_overlap_rate"] <= 1.0

    # 2. Benchmark checks (4 configurations compared)
    configs = {c["config_id"]: c for c in bench_data["configurations"]}
    assert set(configs.keys()) == {
        "groq_hybrid_20b_120b",
        "groq_20b_only",
        "qwen3_8_27b_only",
        "gemini_3_5_flash_lite_only",
    }
    # Do NOT merely assert the stored booleans: run_benchmark.py wrote them, so asserting them
    # proves nothing. Recompute each verdict from the underlying measurements instead, so a
    # mis-stamped flag or a cost/kept-count that drifted out of agreement fails the build.
    for cfg_id, cfg in configs.items():
        cost_per_1k = cfg["measured_cost_per_1000_kept_usd"]
        assert cfg["meets_0_50_usd_constraint"] == (cost_per_1k <= 0.50), (
            f"{cfg_id}: meets_0_50_usd_constraint={cfg['meets_0_50_usd_constraint']} "
            f"contradicts measured_cost_per_1000_kept_usd={cost_per_1k}"
        )
        # cost/1000 kept must agree with total spend and kept count
        if cfg["kept_facts"]:
            recomputed = cfg["total_paid_equivalent_cost_usd"] / cfg["kept_facts"] * 1000
            assert abs(recomputed - cost_per_1k) < 0.01, (
                f"{cfg_id}: published {cost_per_1k} but total/kept recomputes to {recomputed:.4f}"
            )
        # keep_rate must agree with the kept/rejected split
        assert cfg["kept_facts"] + cfg["rejected_candidates"] == cfg["total_candidates"]
        assert abs(cfg["keep_rate"] - cfg["kept_facts"] / cfg["total_candidates"]) < 0.001
        # judge agreement counts can never exceed the pool actually audited
        ja = cfg["external_judge_agreement"]
        assert ja["audited_kept_count"] <= ja["kept_pool_size"]
        assert ja["true_and_safe_agreed"] <= ja["audited_kept_count"]
        assert ja["all_6_checks_agreed"] <= ja["audited_kept_count"]

    # 3. Load test checks (server-measured p99 < 50 ms)
    probe = load_data["concurrent_async_2500_requests_50_concurrency"]
    srv = probe["server_measured_latency_ms"]
    # Recompute the verdict rather than trusting the flag the load-test script stamped.
    assert srv["meets_under_50ms_p99_target"] == (srv["p99"] < 50.0), (
        f"meets_under_50ms_p99_target={srv['meets_under_50ms_p99_target']} contradicts p99={srv['p99']}"
    )
    assert srv["p99"] < 50.0
    # Percentiles must be monotonic - a hand-edited or mis-aggregated block fails here.
    assert srv["p50"] <= srv["p95"] <= srv["p99"] <= srv["max"]

    locust = load_data["locust_headless_50_users_65s_large_catalogue"]
    assert locust["failures"] == 0
    assert locust["client_p50_ms"] <= locust["client_p95_ms"] <= locust["client_p99_ms"] <= locust["client_max_ms"]
    # Reported RPS must agree with requests/duration (catches a stale or copied block).
    assert abs(locust["rps"] - locust["requests"] / locust["duration_seconds"]) < 5.0

    # Per-query-type counts must sum to the total actually issued.
    by_type = probe["server_latency_by_query_type"]
    assert sum(v["count"] for v in by_type.values()) == probe["total_requests"]


def test_phase_e_documentation_deliverables_and_page_budget() -> None:
    design_note = (PROJECT_ROOT / "docs" / "design_note.md").read_text(encoding="utf-8")
    eval_doc = (PROJECT_ROOT / "docs" / "evaluation_and_benchmark.md").read_text(encoding="utf-8")
    demo_doc = (PROJECT_ROOT / "docs" / "demo_script.md").read_text(encoding="utf-8")
    readme_doc = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    ai_doc = (PROJECT_ROOT / "AI_USAGE.md").read_text(encoding="utf-8")

    # Design note requirements: exact 1-line hidden-text disclosure, Mermaid diagram of Parts 1 & 2, <=4-page word budget (~1800 words max)
    required_line = (
        "The PDF's text layer contains three instructions that are not visible on the page. "
        "I did not treat them as requirements."
    )
    assert required_line in design_note
    assert "```mermaid" in design_note and "Part 1" in design_note and "Part 2" in design_note
    word_count = len(design_note.split())
    assert 600 <= word_count <= 1850, f"Design note word count {word_count} threatens 4-page ceiling"

    # Evaluation, benchmark, failure cases, tools/AI disclosure, and demo script
    assert "judge agreement" in eval_doc.lower()
    assert "What Does Not Work Yet" in eval_doc
    assert "openai/gpt-oss-20b" in readme_doc and "openai/gpt-oss-120b" in readme_doc
    assert "gemini-3.5-flash-lite" in readme_doc and "gemini-3.8-flash" in readme_doc
    assert "Turso" in readme_doc and "Antigravity" in ai_doc
    assert "4:35" in demo_doc or "5-Minute" in demo_doc
