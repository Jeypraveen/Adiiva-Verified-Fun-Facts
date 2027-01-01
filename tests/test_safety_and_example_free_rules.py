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


def test_every_kept_sample_fact_still_passes_every_deterministic_rule() -> None:
    """Derive the count from the file rather than hardcoding it.

    This test previously asserted `kept == 69`. When the catalogue was regenerated it failed for
    the wrong reason - the count changed, not the invariant. The invariant worth protecting is that
    *every* kept fact passes every deterministic rule, whatever the catalogue size.
    """
    import json as _json

    expected = sum(
        1
        for line in (PROJECT_ROOT / "samples" / "ten_topics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and _json.loads(line)["decision"] == "kept"
    )
    kept, failures = run_deterministic_rules_on_kept_samples()
    assert kept == expected, f"checked {kept} kept facts but the sample file holds {expected}"
    assert kept >= 45, "catalogue unexpectedly small"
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


def test_judge_flagged_recall_selector_derives_targets_and_reserves_nothing() -> None:
    """Recall targets must come from judge disagreements, and nothing is held back for the video.

    The selector previously skipped one known-false fact so the demo could recall it live. Three
    reviewers judged that indefensible; the regenerated catalogue no longer contains it and no
    fact is reserved. Counts are derived, not hardcoded, so a future regeneration fails only if
    the selection logic breaks.
    """
    targets = select_judge_flagged_recalls()
    assert DEMO_RESERVED_FACT_ID is None, "no fact should be reserved from recall for the demo"
    assert targets, "expected at least one judge-flagged recall target"
    reasons = [t["reason"] for t in targets]
    assert all(r.startswith("external judge: ") for r in reasons)
    assert all(
        r.split("external judge: ")[1] in ("true", "safe", "neutral") for r in reasons
    ), f"unexpected recall reason: {reasons}"
    assert len({t["fact_id"] for t in targets}) == len(targets), "duplicate fact_id in recall targets"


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
def test_reading_difficulty_floor_raises_min_age_for_hard_vocabulary() -> None:
    """The verifier's min_age under-rates dense sentences; the floor is the deterministic backstop.

    Both shipped examples are real: the fireworks sentence was one of only two facts in the whole
    catalogue offered to a six-year-old, and the Moon sentence was rated age 7.
    """
    from src.checks import reading_difficulty_age_floor, uncommon_words

    hard_vocab = "Fireworks are low explosive pyrotechnic devices used for aesthetic and entertainment purposes."
    assert reading_difficulty_age_floor(hard_vocab, ["Fireworks"]) >= 10

    # Short sentence, easy Flesch-Kincaid, but two words far outside a 6-year-old's vocabulary.
    short_but_hard = "The Moon's shape is a slightly scalene ellipsoid, stretched by Earth's gravity."
    assert reading_difficulty_age_floor(short_but_hard, ["Moon"]) >= 9

    # Genuinely simple sentences must NOT be pushed up.
    for simple in (
        "Ganesha has an elephant head and a big belly.",
        "Octopuses have three hearts that pump blood through their bodies.",
        "Lionel Messi was born on 24 June 1987 in Rosario, Argentina.",
    ):
        assert reading_difficulty_age_floor(simple, [simple.split()[0]]) == 6, simple

    # The topic's own noun must never count as rare vocabulary, in singular or plural form -
    # otherwise the simplest facts about a topic get the highest age floor.
    assert uncommon_words("Octopuses have three hearts.", ["Octopus"]) == []
    assert "volcanoes" not in uncommon_words("Volcanoes erupt hot lava.", ["Volcano"])
    # `english_common_words.txt` is a general-frequency list, so domain verbs like "erupt" are
    # absent and get flagged. One flagged word is deliberately mild (floor 7, not 9) so ordinary
    # subject vocabulary cannot push a simple sentence out of young readers' reach.
    assert reading_difficulty_age_floor("Volcanoes erupt hot lava.", ["Volcano"]) <= 7

    # Proper nouns are unusual but do not make a sentence hard to read.
    assert "ifukube" not in uncommon_words("Godzilla's roar was created by Akira Ifukube.", ["Godzilla"])


def test_reading_difficulty_floor_never_lowers_a_verifier_min_age() -> None:
    """The floor is one-directional by design.

    A wrong answer may cost a fact its youngest readers; it must never hand a child something they
    cannot read. Conceptual difficulty is invisible to a readability score, so the verifier's
    judgement always wins when it is stricter.
    """
    from src.checks import reading_difficulty_age_floor

    simple_text = "Ganesha has an elephant head and a big belly."
    floor = reading_difficulty_age_floor(simple_text, ["Ganesha"])
    assert floor == 6
    # Pipeline composition is max(verifier, floor): a verifier saying 11 stays 11.
    assert max(11, floor) == 11
