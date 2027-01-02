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


def test_published_figures_recompute_from_the_raw_sample_data() -> None:
    """Cross-artifact check: derive the headline numbers from samples/, not from results/.

    The other integrity tests verify that results/*.json agrees with ITSELF. An independent review
    falsified the claim that this "verifies rather than restates": cutting every benchmark cost
    tenfold and setting judge agreement to 100%, consistently, left all 84 tests passing. Internal
    consistency is trivially forgeable by anyone editing the file.

    This recomputes the published figures from samples/ten_topics.jsonl and its run summary - files
    produced by a different stage - so a number edited in results/ no longer agrees with the data it
    claims to summarise.
    """
    jsonl = (PROJECT_ROOT / "samples" / "ten_topics.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in jsonl if line.strip()]
    kept = [r for r in rows if r["decision"] == "kept"]
    rejected = [r for r in rows if r["decision"] != "kept"]
    summary = json.loads((PROJECT_ROOT / "samples" / "ten_topics_run_summary.json").read_text(encoding="utf-8"))
    ev = json.loads((PROJECT_ROOT / "results" / "evaluation_results.json").read_text(encoding="utf-8"))

    # 1. The run summary must describe the JSONL actually committed.
    assert summary["jsonl_lines"] == len(rows)
    assert summary["kept_facts"] == len(kept)
    assert summary["rejected_candidates"] == len(rejected)

    # 2. Cost per 1,000 must recompute from the summary's own token spend and kept count.
    recomputed_cost = summary["total_paid_equivalent_cost_usd"] / len(kept) * 1000
    assert abs(recomputed_cost - summary["measured_cost_per_1000_kept_usd"]) < 0.001
    assert abs(ev["cost_analysis"]["measured_cost_per_1000_kept_usd"] - recomputed_cost) < 0.001

    # 3. Per-topic ledger must sum to the totals it is summarised by.
    ledger = summary["per_topic_ledger"]
    assert sum(t["kept_count"] for t in ledger) == len(kept)
    assert sum(t["rejected_count"] for t in ledger) == len(rejected)
    assert abs(sum(t["cost_usd"] for t in ledger) - summary["total_paid_equivalent_cost_usd"]) < 1e-6

    # 4. The evaluation's pools must match the sample file, and agreement counts cannot exceed them.
    pr = ev["precision_and_recall_judge_agreement"]
    assert pr["kept_pool_size"] == len(kept)
    assert pr["rejected_pool_total"] == len(rejected)
    assert pr["kept_true_and_safe_agreed_count"] <= pr["audited_kept_count"]
    assert pr["kept_all_6_checks_agreed_count"] <= pr["audited_kept_count"]

    # 5. Published rates must equal count/pool, so editing one without the other fails.
    assert abs(
        pr["judge_agreement_precision_true_and_safe"]
        - pr["kept_true_and_safe_agreed_count"] / pr["audited_kept_count"]
    ) < 0.001
    assert abs(
        pr["judge_agreement_precision_all_checks"]
        - pr["kept_all_6_checks_agreed_count"] / pr["audited_kept_count"]
    ) < 0.001

    # 6. Anchor the agreement COUNTS to the per-fact records that justify them.
    #    Without this, setting agreed=69 and the rate to 1.0 together is self-consistent and passes.
    #    The file also stores every individual disagreement, so a forged headline count now
    #    contradicts the evidence list it claims to summarise.
    assert len(pr["kept_true_safe_disagreements"]) == (
        pr["audited_kept_count"] - pr["kept_true_and_safe_agreed_count"]
    ), "true/safe agreement count does not match the number of recorded disagreements"
    assert len(pr["kept_any_check_disagreements"]) == (
        pr["audited_kept_count"] - pr["kept_all_6_checks_agreed_count"]
    ), "all-6 agreement count does not match the number of recorded disagreements"
    assert len(pr["good_facts_thrown_away_examples"]) == pr["good_facts_thrown_away_count_fn"], (
        "false-negative count does not match the number of recorded examples"
    )

    # 7. Every kept fact must still satisfy the structural guarantees the README advertises.
    assert all(len(r["fact_text"]) <= 140 for r in rows)
    assert all(r["evidence"] for r in kept)
    assert all(not r["rejection_reasons"] == [] for r in rejected)


def test_documented_test_count_matches_the_suite_actually_collected(request) -> None:
    """Stop the documented test count drifting from reality.

    Every doc edit today carried a hand-typed count, and at one point README said 85 while the
    suite ran 86. That is precisely the class of claim-versus-artifact mismatch this submission
    argues against elsewhere, so it should be enforced rather than re-checked by eye.

    `session.testscollected` is the number pytest actually collected for this run, so running a
    subset (`-k`) legitimately reports fewer; the check only binds on a full run.
    """
    import re

    collected = request.session.testscollected
    # Only bind on a whole-suite run (`pytest`, as the README and CI invoke it). Any narrowing -
    # a named file, a -k filter, a marker - legitimately collects fewer and must not fail here.
    narrowed = bool(
        request.config.option.file_or_dir
        or request.config.option.keyword
        or getattr(request.config.option, "markexpr", "")
    )
    if narrowed:
        return

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    documented = {int(n) for n in re.findall(r"`(\d{2,3})` offline unit", readme)}
    documented |= {int(n) for n in re.findall(r"\((\d{2,3}) Tests, No API Keys", readme)}
    documented |= {int(n) for n in re.findall(r"runs all `(\d{2,3})` offline tests", readme)}
    assert documented, "no documented test count found in README.md"
    assert documented == {collected}, (
        f"README documents {sorted(documented)} tests but pytest collected {collected}. "
        "Update README.md, STATUS.md and AI_USAGE.md together."
    )


def test_headline_figures_in_the_docs_match_the_measured_artifacts() -> None:
    """Catch the failure mode that survived four reviews: prose drifting from the JSON.

    Every other integrity test compares artifact to artifact. None of them read the documentation,
    so after the catalogue was regenerated `docs/evaluation_and_benchmark.md` still reported the
    previous run's 69 kept facts, 89.86% precision and 66.67% recall, and its cost table summed to
    $0.3405 under a $0.4034 total. A fifth reviewer found it by hand.

    This asserts that the headline numbers appearing in prose are the measured ones, and that no
    superseded value is still being claimed anywhere.
    """
    import re

    ev = json.loads((PROJECT_ROOT / "results" / "evaluation_results.json").read_text(encoding="utf-8"))
    pr = ev["precision_and_recall_judge_agreement"]
    cost = ev["cost_analysis"]["measured_cost_per_1000_kept_usd"]
    kept = pr["kept_pool_size"]

    docs = {
        name: (PROJECT_ROOT / name).read_text(encoding="utf-8")
        for name in ("README.md", "STATUS.md", "docs/evaluation_and_benchmark.md", "docs/demo_script.md")
    }

    # 1. The current figures must appear where the docs discuss results.
    must_appear = {
        "cost per 1,000": f"${cost}",
        "true&safe pct": f"{pr['judge_agreement_precision_true_and_safe'] * 100:.2f}%",
        "all-6 pct": f"{pr['judge_agreement_precision_all_checks'] * 100:.2f}%",
    }
    joined = "\n".join(docs.values())
    for label, token in must_appear.items():
        assert token in joined, f"current {label} ({token}) appears in no document"

    # 2. No superseded figure may still be asserted. Each is allowed ONLY next to an explicit
    #    before/after marker, so the regeneration comparison in section 3.0 stays legal.
    # 2. Assert the exact COMPOSITE renderings - percentage together with the fraction it came
    #    from. A line-level "is this a comparison?" heuristic was tried first and does not work:
    #    the README's judge-agreement line legitimately contains "up from `80.83%`" for the rerun
    #    figure, so any line-level exemption silently whitelists the whole line. Pairing each
    #    percentage with its numerator/denominator is unambiguous - change either half and the
    #    composite stops matching.
    composites = [
        f"`{pr['judge_agreement_precision_true_and_safe'] * 100:.2f}%` (`{pr['kept_true_and_safe_agreed_count']} / {pr['audited_kept_count']}`)",
        f"`{pr['judge_agreement_precision_all_checks'] * 100:.2f}%` (`{pr['kept_all_6_checks_agreed_count']} / {pr['audited_kept_count']}`)",
    ]
    readme = docs["README.md"]
    for composite in composites:
        assert composite in readme, (
            f"README.md does not carry the current composite figure {composite!r}. "
            "Either the percentage or its fraction has drifted from results/evaluation_results.json."
        )

    # 3. Superseded *composites* must appear nowhere: a stale percentage paired with its stale
    #    fraction can never be a legitimate before/after mention of a current number.
    superseded_composites = [
        "`89.86%` (`62 / 69`)",
        "`34.78%` (`24 / 69`)",
        "`66.67%` (`24 / 36`)",
        "24 / 69 = 34.8%",
        "12 / 36 = 33.3%",
    ]
    for name, text in docs.items():
        for token in superseded_composites:
            assert token not in text, f"{name}: superseded composite {token!r} is still present"

    # 3. The cost breakdown table must sum to the published total, which is how the
    #    $0.3405-under-$0.4034 inconsistency slipped through.
    components = ev["cost_analysis"]["where_the_money_goes_per_1000_kept_usd"]
    assert abs(sum(components.values()) - cost) < 0.001, (
        f"cost components sum to {sum(components.values()):.4f} but the published total is {cost}"
    )
    eval_doc = docs["docs/evaluation_and_benchmark.md"]
    for value in components.values():
        if value:
            assert f"${value:.4f}" in eval_doc, f"cost component ${value:.4f} missing from the cost table"

    # 4. Kept-fact count in prose must match the sample file.
    assert f"`{kept}` kept" in joined or f"{kept} kept" in joined, f"kept count {kept} appears in no document"

    # 5. Direct section-by-section drift checks across evaluation_and_benchmark.md, design_note.md,
    #    README.md, STATUS.md, AI_USAGE.md, and demo_script.md (closing the gaps found in review #6).
    from scripts.recall_external_review_flagged import EXTERNAL_REVIEW_RECALLS
    from scripts.recall_judge_flagged import select_judge_flagged_recalls

    bench = json.loads((PROJECT_ROOT / "results" / "benchmark_results.json").read_text(encoding="utf-8"))
    load = json.loads((PROJECT_ROOT / "results" / "load_test_results.json").read_text(encoding="utf-8"))
    design_note = (PROJECT_ROOT / "docs" / "design_note.md").read_text(encoding="utf-8")
    ai_usage = (PROJECT_ROOT / "AI_USAGE.md").read_text(encoding="utf-8")

    # 5a. Section 1.1 & 1.3 of evaluation_and_benchmark.md must match evaluation_results.json
    rerun = ev["uncached_rerun_comparability"]
    fun_dist = pr["fun_score_distribution_vs_judge"]
    required_eval_tokens = [
        f"`{pr['kept_pool_size'] + pr['rejected_pool_total']}` total candidates",
        f"`{pr['rejected_content_pool_audited']} / {pr['rejected_content_pool_total']}`",
        f"`{ev['judge_tokens_used']:,}` judge tokens",
        f"`{fun_dist['3']['judge_fun_passed']} / {fun_dist['3']['kept_count']}`",
        f"`{fun_dist['4']['judge_fun_passed']} / {fun_dist['4']['kept_count']}`",
        f"`{pr['judge_agreement_recall_all_checks'] * 100:.2f}%`",
        f"`{rerun['live_api_calls']['total']}` Groq calls",
        f"`{rerun['live_tokens_spent']:,}` total tokens",
        f"`{rerun['live_reasoning_tokens_spent']:,}` reasoning tokens",
        f"`{rerun['total_kept_across_6_runs']}` kept facts across the 6 runs",
        f"`${rerun['measured_cost_per_1000_kept_usd_fix1_reruns']:.4f} / 1,000`",
    ]
    for tok in required_eval_tokens:
        assert tok in eval_doc, f"evaluation_and_benchmark.md is missing current JSON figure {tok!r}"

    # Stale rerun or pre-regeneration headline tokens must never reappear in evaluation_and_benchmark.md
    forbidden_eval_tokens = [
        "43,686",
        "4,282",
        "$0.2727",
        "`18` Groq calls",
        "`53` kept facts",
        "`111` total candidates",
        "`36 / 40`",
        "9x better",
        "`92.06%` | `92.06%`",
        "`42.86%` | `42.86%`",
        "`64.29%` | `64.29%`",
    ]
    for bad in forbidden_eval_tokens:
        assert bad not in eval_doc, f"evaluation_and_benchmark.md still contains stale/corrupted token {bad!r}"

    # 5b. Section 3.1 Before/After table must preserve both true Before values and current After values
    for before_after_tok in ("`89.86% (62/69)`", "`34.78% (24/69)`", "`80.83%`", "`66.67% (24/36)`"):
        assert before_after_tok in eval_doc, f"Before/After table lost historical Before figure {before_after_tok!r}"

    # 5c. Benchmark & load-test figures must match benchmark_results.json and load_test_results.json
    b_cfgs = {c["config_id"]: c for c in bench["configurations"]}
    hyb = b_cfgs["groq_hybrid_20b_120b"]
    solo = b_cfgs["groq_20b_only"]
    probe = load["concurrent_async_2500_requests_50_concurrency"]
    locust = load["locust_headless_50_users_65s_large_catalogue"]
    for tok in (
        f"${hyb['measured_cost_per_1000_kept_usd']:.4f}",
        f"${solo['measured_cost_per_1000_kept_usd']:.4f}",
        f"{hyb['external_judge_agreement']['true_and_safe_agreement_rate'] * 100:.2f}%",
        f"{solo['external_judge_agreement']['true_and_safe_agreement_rate'] * 100:.2f}%",
        f"{probe['server_measured_latency_ms']['p99']:.3f} ms",
        f"{locust['rps']:,.1f} RPS",
    ):
        assert tok in eval_doc and tok in docs["README.md"], f"Metric {tok!r} drifted in README or evaluation doc"

    # 5d. design_note.md monthly scale math must recompute from current sample cost ($0.4034/1K) + $608 infra
    expected_llm_sync = round(3000 * cost)
    expected_llm_batch = round(1500 * cost)
    expected_tot_sync = 608 + expected_llm_sync
    expected_tot_batch = 608 + expected_llm_batch
    expected_backfill_k = round(50000 * cost / 1000, 1)
    for dn_tok in (
        "95M-121M",
        f"`${expected_llm_sync:,}`",
        f"`${expected_llm_batch:,}`",
        f"`${expected_tot_sync:,} / mo`",
        f"`${expected_tot_batch:,} / mo`",
        f"${expected_backfill_k:.1f}K",
    ):
        assert dn_tok in design_note, f"design_note.md scale figure {dn_tok!r} drifted from sample cost ${cost}"
    for stale_dn in ("95M-104M", "$1,541", "$1,074", "$15.5K"):
        assert stale_dn not in design_note, f"design_note.md still carries stale figure {stale_dn!r}"

    # 5e. Active and recalled fact counts must agree across all operational docs
    n_judge_recalls = len(select_judge_flagged_recalls())
    n_ext_recalls = len(EXTERNAL_REVIEW_RECALLS)
    expected_recalled = n_judge_recalls + n_ext_recalls
    expected_active = kept - expected_recalled
    for doc_label, doc_body in (
        ("README.md", docs["README.md"]),
        ("STATUS.md", docs["STATUS.md"]),
        ("AI_USAGE.md", ai_usage),
        ("docs/design_note.md", design_note),
        ("docs/evaluation_and_benchmark.md", eval_doc),
        ("docs/demo_script.md", docs["docs/demo_script.md"]),
    ):
        assert f"`{expected_active}` active" in doc_body, (
            f"{doc_label} does not report `{expected_active}` active facts ({kept} kept - {expected_recalled} recalled)"
        )
        assert "`58` active" not in doc_body, f"{doc_label} still claims `58` active facts"
