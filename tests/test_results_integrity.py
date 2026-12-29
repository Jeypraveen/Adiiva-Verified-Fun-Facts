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

    # 1. Evaluation checks
    pr = eval_data["precision_and_recall_judge_agreement"]
    assert pr["kept_pool_size"] == 68
    assert 0.80 <= pr["judge_agreement_precision_true_and_safe"] <= 1.0
    assert 0.70 <= pr["judge_agreement_recall_all_checks"] <= 1.0
    assert "judge_agreement" in pr["epistemic_label"]

    cost = eval_data["cost_analysis"]
    assert 0.01 < cost["measured_cost_per_1000_kept_usd"] <= 0.50

    # 2. Benchmark checks (4 configurations compared)
    configs = {c["config_id"]: c for c in bench_data["configurations"]}
    assert set(configs.keys()) == {
        "groq_hybrid_20b_120b",
        "groq_20b_only",
        "qwen3_8_27b_only",
        "gemini_3_5_flash_lite_only",
    }
    assert configs["groq_hybrid_20b_120b"]["meets_0_50_usd_constraint"] is True
    assert configs["qwen3_8_27b_only"]["meets_0_50_usd_constraint"] is False

    # 3. Load test checks (server-measured p99 < 50 ms)
    srv = load_data["concurrent_async_2500_requests_50_concurrency"]["server_measured_latency_ms"]
    assert srv["meets_under_50ms_p99_target"] is True
    assert srv["p99"] < 50.0
    assert load_data["locust_headless_50_users_12s"]["failures"] == 0
