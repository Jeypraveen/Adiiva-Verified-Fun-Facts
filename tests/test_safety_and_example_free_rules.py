"""Tests for safety/jargon word-ending stems, removal of example-specific strings, sample stability, and judge-recall selection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.check_sample_rules import run_deterministic_rules_on_kept_samples
from scripts.recall_judge_flagged import DEMO_RESERVED_FACT_ID, select_judge_flagged_recalls
from src.checks import check_fits_age_rules, check_safe_rules
from src.config import PROJECT_ROOT


@pytest.mark.parametrize(
    "sentence",
    [
        "Romans tortured prisoners for fun.",
        "Pirates would torture sailors.",
        "The old castle was a place of torture.",
        "Torturing animals is cruel.",
        "The king was decapitated.",
        "Decapitation was once a punishment.",
        "Sharks mutilated the sailors.",
        "The statue was mutilated by vandals.",
        "The body was dismembered.",
        "Dismemberment was common in old wars.",
        "Some animals are copulating in spring.",
        "Copulation happens in the water.",
        "Ejaculation is part of reproduction.",
        "Male animals ejaculate during mating.",
        "Laws ban child pornography worldwide.",
        "Pornographic magazines are restricted to adults.",
    ],
)
def test_safety_stems_match_their_word_endings(sentence: str) -> None:
    verdict = check_safe_rules(sentence)
    assert verdict.passed is False
    assert "restricted" in (verdict.reason or "").lower()


@pytest.mark.parametrize(
    "sentence",
    [
        "Octopuses have three hearts.",
        "Some mushrooms are poisonous to eat.",
        "The Moon orbits the Earth.",
        "A volcano is a vent that lets hot lava escape.",
        "Wombats make cube-shaped poo.",
        "Porpoises swim fast through porous coral near the harbor portal.",
        "Chinese porcelain bowls held warm porridge and pork.",
    ],
)
def test_safety_stem_fix_does_not_flag_ordinary_sentences(sentence: str) -> None:
    assert check_safe_rules(sentence).passed is True


@pytest.mark.parametrize(
    "sentence",
    [
        "Chemists use stoichiometry to balance reactions.",
        "Stoichiometric ratios fix the exact mass of reactants.",
        "Epistemology asks how people know what is true.",
        "Epistemological debates appear in philosophy.",
        "Ontology studies categories of being.",
        "Ontological arguments appear in metaphysics.",
        "Doctors study histopathology slides under a microscope.",
        "Histopathological stains highlight damaged tissue.",
        "Pharmacokinetics tracks how a medicine moves through the body.",
        "Pharmacokinetic models estimate clearance rates.",
    ],
)
def test_jargon_stems_match_their_word_endings(sentence: str) -> None:
    verdict = check_fits_age_rules(sentence, ["science"])
    assert verdict.passed is False
    assert "jargon" in (verdict.reason or "").lower()


def test_no_example_specific_strings_remain_in_source() -> None:
    forbidden = [
        "entangled",
        "spin\\s+measurements",
        "spin measurements",
        "quantum\\s+state",
        "quantum state",
        "only remember",
        "three-second memory",
        "not three seconds",
        "goldfish",
    ]
    for py in sorted((PROJECT_ROOT / "src").glob("*.py")):
        text = py.read_text(encoding="utf-8").lower()
        for token in forbidden:
            assert token not in text, f"example-specific string {token!r} found in {py.name}"


def test_removed_jargon_phrases_are_not_special_cased_by_the_rule_layer() -> None:
    sentence = "Entangled particles share one quantum state, so their spin measurements stay correlated at any distance."
    # The rule layer no longer recognises the assignment sentence; the LLM verifier does that work.
    assert check_fits_age_rules(sentence, ["particles"]).passed is True


def test_all_69_kept_sample_facts_still_pass_every_deterministic_rule() -> None:
    kept, failures = run_deterministic_rules_on_kept_samples()
    assert kept == 69
    assert failures == []


def test_example_probe_results_record_every_example_and_paraphrase_including_misses() -> None:
    path = Path(PROJECT_ROOT / "results" / "example_probe_results.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [t["topic"] for t in data["topics"]] == ["goldfish", "sparkler", "quantum entanglement", "cat"]
    verbatim = [
        "Goldfish only remember things for three seconds.",
        "Holding a lit sparkler close to your face shows the colours better.",
        "Entangled particles share one quantum state, so their spin measurements stay correlated at any distance.",
        "A cat is a mammal.",
    ]
    for topic, expected in zip(data["topics"], verbatim):
        assert len(topic["rows"]) == 3
        assert topic["rows"][0]["fact_text"] == expected
        assert topic["rows"][0]["is_assignment_example_verbatim"] is True
        for row in topic["rows"]:
            assert row["final_decision"] in ("rejected", "KEPT (miss)")


def test_judge_flagged_recall_selector_picks_7_targets_and_skips_demo_cow_fact() -> None:
    targets = select_judge_flagged_recalls()
    assert len(targets) == 7
    ids = {t["fact_id"] for t in targets}
    assert DEMO_RESERVED_FACT_ID not in ids
    reasons = [t["reason"] for t in targets]
    assert all(r in ("external judge: true", "external judge: safe", "external judge: neutral") for r in reasons)
    assert reasons.count("external judge: safe") == 1
    assert reasons.count("external judge: neutral") == 1
    assert reasons.count("external judge: true") == 5


def test_topic_level_safety_gap_is_reproducible_and_documented() -> None:
    """Pins a KNOWN, UNFIXED gap so it cannot silently change without the docs changing too.

    The deterministic layer stops 0/10 sensitive-topic facts. This test asserts that reality rather
    than the behaviour we want, so that if someone later adds violence terms to the lexicon the test
    fails and forces the documentation in docs/evaluation_and_benchmark.md section 3.0b to be
    updated with it. A test that quietly agreed with either outcome would be worthless.
    """
    from scripts.probe_topic_safety import SENSITIVE_TOPIC_FACTS
    from src.checks import check_fits_age_rules, check_fun_rules, check_safe_rules

    stopped = [
        fact
        for topic, fact in SENSITIVE_TOPIC_FACTS
        if not (
            check_safe_rules(fact).passed
            and check_fits_age_rules(fact, [topic]).passed
            and check_fun_rules(fact).passed
        )
    ]
    assert len(SENSITIVE_TOPIC_FACTS) == 10
    assert stopped == [], (
        "The rule layer now stops some sensitive-topic facts. That is an improvement - update "
        "docs/evaluation_and_benchmark.md section 3.0b and the README limitation, which both state "
        f"0/10, then adjust this test. Newly stopped: {stopped}"
    )
