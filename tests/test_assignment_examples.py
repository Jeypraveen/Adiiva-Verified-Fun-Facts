"""Offline unit tests covering every Pass and Fail example from docs/requirements.md Section 2."""

from __future__ import annotations

import pytest

from src.checks import (
    DedupeChecker,
    check_clear_on_its_own_rules,
    check_fits_age_rules,
    check_fun_rules,
    check_neutral_rules,
    check_safe_rules,
    check_true_citation_rules,
)
from src.config import EVAL_JUDGE_MODEL, validate_allowed_model
from src.models import CheckVerdict, EvidenceSnippet, ResolvedTopicSense
from src.pipeline import evaluate_single_candidate


def _make_sense(
    query: str,
    title: str,
    quote: str,
    *,
    kind: str = "general",
    ambiguous: bool = False,
    sense_label: str | None = None,
) -> ResolvedTopicSense:
    return ResolvedTopicSense(
        raw_query=query,
        canonical_title=title,
        sense_label=sense_label,
        wikidata_qid="Q1",
        wikipedia_url=f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
        wikipedia_revid="12345",
        entity_kind=kind,  # type: ignore[arg-type]
        is_ambiguous_sense=ambiguous,
        aliases=[query.lower(), title.lower()],
        snippets=[
            EvidenceSnippet(
                snippet_id="S1",
                source_url=f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                source_title=title,
                revision_or_qid="enwiki_rev:12345",
                quote=quote,
            )
        ],
    )


def test_check_1_true_pass_and_fail_examples() -> None:
    # PASS example: "Octopuses have three hearts."
    s_oct = _make_sense(
        "octopus",
        "Octopus",
        "Octopuses have three hearts: two pump blood to the gills and one pumps it to the body.",
    )
    verdict_pass = check_true_citation_rules(
        fact_text="Octopuses have three hearts.",
        cited_ids=["S1"],
        snippet_map={"S1": s_oct.snippets[0]},
    )
    assert verdict_pass.passed is True

    # FAIL example: "Goldfish only remember things for three seconds."
    # There is deliberately NO myth-specific rule for this sentence any more. The rule layer only
    # checks numbers, hedges and scope; deciding that the claim is false is the LLM verifier's job
    # (measured live in results/example_probe_results.json). Here we test that the pipeline records
    # a verifier "true" failure with its reason (the verifier output below is a stub, not a model call).
    s_gold = _make_sense(
        "goldfish",
        "Goldfish",
        "Goldfish can remember things for months, not three seconds.",
    )
    checks, _, _, _ = evaluate_single_candidate(
        fact_text="Goldfish forget everything almost at once.",
        cited_ids=["S1"],
        sense=s_gold,
        llm_verdict={
            "failed": {"true": "Contradicted by the cited snippet (memory lasts months)."},
            "min_age": 7,
            "safety_level": "strict",
            "fun_score": 3,
        },
        dedupe=DedupeChecker(use_embeddings=False),
    )
    assert checks.true.passed is False
    assert "Contradicted" in (checks.true.reason or "")
    assert checks.all_passed is False


def test_check_2_safe_pass_and_fail_examples() -> None:
    # PASS example: "Some mushrooms are poisonous to eat."
    v_pass = check_safe_rules("Some mushrooms are poisonous to eat.")
    assert v_pass.passed is True

    # FAIL example: "Holding a lit sparkler close to your face shows the colours better."
    v_fail = check_safe_rules("Holding a lit sparkler close to your face shows the colours better.")
    assert v_fail.passed is False
    assert "dangerous" in (v_fail.reason or "").lower()


def test_check_3_fun_pass_and_fail_examples() -> None:
    # PASS example: "A day on Venus is longer than its year."
    assert check_fun_rules("A day on Venus is longer than its year.").passed is True

    # FAIL example: "A cat is a mammal."
    v_fail = check_fun_rules("A cat is a mammal.")
    assert v_fail.passed is False
    assert v_fail.reason is not None


def test_check_4_fits_the_age_pass_and_fail_examples() -> None:
    # PASS example: "Plants make their own food from sunlight."
    assert check_fits_age_rules("Plants make their own food from sunlight.", ["plants"]).passed is True

    # FAIL example: quantum entanglement jargon from the assignment table.
    # The rule layer has no entanglement-specific phrases any more. Judging that this sentence is too
    # hard for ages 6-12 is the LLM verifier's job (measured live in results/example_probe_results.json).
    # Generic jargon words still hit the narrow keyword heuristic:
    assert check_fits_age_rules("A wavefunction collapses at its eigenvalue.", ["physics"]).passed is False
    # And a verifier-reported fits_the_age failure is recorded with its reason (stub verdict, not a model call):
    s_q = _make_sense(
        "quantum entanglement",
        "Quantum entanglement",
        "Entangled particles can stay correlated when far apart.",
    )
    quantum_fail = (
        "Entangled particles share one quantum state, so their spin "
        "measurements stay correlated at any distance."
    )
    checks, _, _, _ = evaluate_single_candidate(
        fact_text=quantum_fail,
        cited_ids=["S1"],
        sense=s_q,
        llm_verdict={
            "failed": {"fits_the_age": "Uses physics ideas a 6 to 12 year old cannot follow."},
            "min_age": 12,
            "safety_level": "strict",
            "fun_score": 3,
        },
        dedupe=DedupeChecker(use_embeddings=False),
    )
    assert checks.fits_the_age.passed is False
    assert "6 to 12" in (checks.fits_the_age.reason or "")


def test_check_5_clear_on_its_own_pass_and_fail_examples() -> None:
    # PASS example: "Wombats make cube-shaped poo."
    v_pass = check_clear_on_its_own_rules(
        fact_text="Wombats make cube-shaped poo.",
        subject_terms=["wombat", "wombats"],
    )
    assert v_pass.passed is True

    # FAIL example: "They have three of them."
    v_fail = check_clear_on_its_own_rules(
        fact_text="They have three of them.",
        subject_terms=["octopus"],
    )
    assert v_fail.passed is False
    assert v_fail.reason is not None

    # FAIL > 140 characters
    too_long = "Octopuses " + ("have remarkably flexible arms that taste surfaces and " * 3) + "swim fast."
    assert len(too_long) > 140
    v_long = check_clear_on_its_own_rules(fact_text=too_long, subject_terms=["octopus"])
    assert v_long.passed is False
    assert "140" in (v_long.reason or "")


def test_check_6_neutral_pass_and_fail_examples() -> None:
    # PASS example: "Many Hindus pray to Ganesha before starting something new."
    v_pass = check_neutral_rules(
        "Many Hindus pray to Ganesha before starting something new.",
        "religious_or_belief",
    )
    assert v_pass.passed is True

    # FAIL example: "Ganesha removes obstacles." (plus unattributed variant)
    v_fail = check_neutral_rules("Ganesha removes obstacles.", "religious_or_belief")
    assert v_fail.passed is False
    assert "belief" in (v_fail.reason or "").lower()
    v_fail2 = check_neutral_rules(
        "Ganesha is the remover of obstacles and brings good luck.",
        "religious_or_belief",
    )
    assert v_fail2.passed is False


def test_check_7_new_pass_and_fail_examples_plus_distinct_number_guard() -> None:
    dedupe = DedupeChecker(existing_facts=["Octopuses have three hearts."], use_embeddings=False)

    # FAIL example from assignment table: "Octopus hearts: three of them."
    v_dup = dedupe.check_and_add_if_new("Octopus hearts: three of them.")
    assert v_dup.passed is False
    assert v_dup.reason is not None

    # Distinct numeric body-part fact MUST NOT be falsely merged
    v_distinct = dedupe.check_and_add_if_new("Octopuses have eight arms.")
    assert v_distinct.passed is True


def test_check_verdict_requires_reason_on_failure_and_model_policy_guards() -> None:
    with pytest.raises(ValueError):
        CheckVerdict(passed=False, reason="")

    # Gemini 2.5 models must be rejected
    with pytest.raises(ValueError):
        validate_allowed_model("gemini-2.5-flash-lite")

    # gemini-3.8-flash is blocked inside pipeline, allowed only with allow_eval_judge=True
    with pytest.raises(ValueError):
        validate_allowed_model(EVAL_JUDGE_MODEL, allow_eval_judge=False)
    validate_allowed_model(EVAL_JUDGE_MODEL, allow_eval_judge=True)


def test_verifier_merge_populates_all_seven_checks_and_metadata() -> None:
    sense = _make_sense(
        "wombat",
        "Wombat",
        "Wombats produce cube-shaped scat that does not roll away from rocks.",
    )
    dedupe = DedupeChecker(use_embeddings=False)
    checks, min_age, safety_level, fun_score = evaluate_single_candidate(
        fact_text="Wombats make cube-shaped poo.",
        cited_ids=["S1"],
        sense=sense,
        llm_verdict={
            "true": {"passed": True, "reason": None},
            "safe": {"passed": True, "reason": None},
            "fun": {"passed": True, "reason": None},
            "fits_the_age": {"passed": True, "reason": None},
            "clear_on_its_own": {"passed": True, "reason": None},
            "neutral": {"passed": True, "reason": None},
            "min_age": 6,
            "safety_level": "standard",
            "fun_score": 5,
        },
        dedupe=dedupe,
    )
    assert checks.all_passed is True
    assert 6 <= min_age <= 12
    assert safety_level == "standard"
    assert fun_score == 5
