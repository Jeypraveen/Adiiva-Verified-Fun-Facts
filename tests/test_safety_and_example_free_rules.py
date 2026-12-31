"""Tests for the safety word-ending fix, removal of example-specific strings, and sample-rule stability."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.checks import check_fits_age_rules, check_safe_rules
from src.config import PROJECT_ROOT
from scripts.check_sample_rules import run_deterministic_rules_on_kept_samples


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
    ],
)
def test_safety_stem_fix_does_not_flag_ordinary_sentences(sentence: str) -> None:
    assert check_safe_rules(sentence).passed is True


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
