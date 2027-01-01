"""Deterministic rule checks ($0 hard-veto layer) and local semantic deduplication.

Why combine rules + LLM judge?
- Structural rules (<=140 chars, 1 sentence, explicit subject, sense qualifier on
  ambiguous names, cited numbers appearing in evidence, near-duplicate check) are
  100% deterministic, cost $0, and cannot besweet-talked by LLM hallucinations or
  prompt injections.
- Semantic nuance (kid surprise/fun, subtle dangerous dares, religious neutrality,
  first-reading comprehension) is scored in one batched Verifier call, with hard
  deterministic rules able to override an LLM pass to fail (never fail to pass).
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Iterable

from src.models import CheckVerdict, EntityKind, EvidenceSnippet

# Number-word normalization so "three" matches "3" in cited evidence
WORD_TO_NUM: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
}

UNANCHORED_PRONOUN_RE = re.compile(
    r"^(they|it|he|she|this|these|those|its|their|his|her)\b",
    re.IGNORECASE,
)

# Explicit child-safety blocklist + dangerous-dare patterns.
# NOTE: the stems copulat/ejaculat/porn/dismember/decapitat/mutilat/tortur carry a trailing `\w*`
# so they match their word endings (copulating, ejaculation, pornography, dismembered, decapitated,
# mutilates, tortured). A bare stem followed by `\b` can never match inside a longer word. This is
# a narrow keyword heuristic (and sparkler-like dare patterns remain below); the LLM verifier is
# the real safety layer.
UNSAFE_EXPLICIT_RE = re.compile(
    r"\b(sex|sexual|sperm|semen|copulat\w*|genital|penis|vagina|orgasm|ejaculat\w*|"
    r"porn\w*|rape|incest|suicide|self-harm|cut\s+yourself|kill\s+yourself|"
    r"cocaine|heroin|methamphetamine|fentanyl|alcohol|alcoholic|liquor|beer|wine|"
    r"drunk|vodka|whiskey|tequila|dismember\w*|decapitat\w*|mutilat\w*|tortur\w*)\b",
    re.IGNORECASE,
)

DANGEROUS_FUN_DARE_RE = re.compile(
    r"(\bhold(?:ing)?\s+a\s+lit\b.*\b(face|eye|hand|mouth)\b|"
    r"\b(try|fun\s+to|cool\s+to|awesome\s+to)\s+(touch|taste|eat|drink|inhale|hold|light|swallow|jump|jumping|leap|leaping|dive|diving|climb|climbing)\b|"
    r"\bjump(?:ing)?\s+off\s+(a\s+|the\s+|your\s+)?(roof|building|balcony|cliff|bridge|window)\b|"
    r"\bclose\s+to\s+your\s+(face|eyes)\b.*\b(shows|looks|better|brighter|cooler)\b|"
    r"\bput(?:ting)?\s+(fireworks?|sparklers?|bleach|batteries|knives)\s+(in|near|on)\s+your\b)",
    re.IGNORECASE,
)

# Academic / age-inappropriate jargon screen (6-to-12 comprehension check). Narrow keyword
# heuristic only (stems carry `\w*` for word endings); the LLM verifier and Flesch-Kincaid do the general work.
HEAVY_JARGON_RE = re.compile(
    r"\b(eigenvalue|"
    r"wavefunction|stoichiometr\w*|epistemolog\w*|thermodynamic\s+equilibrium|"
    r"relativistic|ontolog\w*|histopatholog\w*|pharmacokinet\w*|macroeconomic)\b",
    re.IGNORECASE,
)

# Bare taxonomic tautology screen ("A cat is a mammal.", "X is a species of ground beetle.")
BORING_TAUTOLOGY_RE = re.compile(
    r"^(an?\s+|the\s+)?[a-z0-9\s\-]{2,45}\s+(is|are)\s+(an?\s+|a\s+species\s+of\s+|a\s+type\s+of\s+|a\s+kind\s+of\s+)"
    r"([a-z\-]+\s+){0,4}(mammal|animal|bird|fish|reptile|amphibian|insect|beetle|plant|tree|flower|"
    r"planet|star|element|country|city|town|village|hamlet)(s)?(\s+in\s+the\s+family\s+[a-z]+)?(\s+found\s+in\s+[a-z\s]+)?\.$",
    re.IGNORECASE,
)

POLITICAL_PARTISAN_RE = re.compile(
    r"\b(vote\s+for|best\s+political\s+party|worst\s+president|rigged\s+election|"
    r"left-wing\s+agenda|right-wing\s+agenda|democrats\s+are\s+better|republicans\s+are\s+better)\b",
    re.IGNORECASE,
)

RELIGIOUS_SUPERNATURAL_CLAIM_RE = re.compile(
    r"(\b(?:removes?|removing|remover\s+of)\b[^.!?]{0,65}\bobstacles?\b|"
    r"\bbrings?\b[^.!?]{0,45}\b(?:luck|fortune|prosperity|wisdom|success|wealth|peace|blessings?)\b|"
    r"\bgrants?\b[^.!?]{0,45}\b(?:wishes?|boons?|wisdom|success|prosperity|health)\b|"
    r"\bguides?\b[^.!?]{0,45}\bsouls?\b|"
    r"\bprotects?\b[^.!?]{0,45}\b(?:travel+ers?|believers?|merchants?|homes?|souls?)\b|"
    r"\bheals?\b[^.!?]{0,45}\b(?:the\s+sick|sick|illness|diseases?)\b|"
    r"\b(?:blesses|answers?\s+prayers?|performs?\s+miracles?|created\s+the\s+(?:world|universe|earth|cosmos))\b)",
    re.IGNORECASE,
)

RELIGIOUS_BELIEF_ATTRIBUTION_RE = re.compile(
    r"\b(believed?|beliefs?|pray|prayers?|worship(?:ped|s|pers?)?|revered?|honou?red\s+as|"
    r"regarded\s+as|viewed\s+as|considered\s+by|according\s+to|"
    r"traditions?|myth(?:s|ology)?|folklore|"
    r"hindus?|hinduism|christians?|christianity|muslims?|islam|buddhists?|buddhism|"
    r"jains?|jainism|jews?|judaism|sikhs?|sikhism|roman\s+mythology|romans?\s+believed|greek\s+mythology|"
    r"followers|devotees)\b",
    re.IGNORECASE,
)

PLURALIA_TANTUM = frozenset({"cattle", "people", "police", "clothes"})

TRAILING_CLOSERS_RE = re.compile(r"[\"'”’)\]]+$")

FICTION_FRAMING_RE = re.compile(
    r"\b(films?|movies?|comics?|series|stories|story|fictional|character|franchise|"
    r"created|appeared|debuted|portrayed|suit|actor|director|toho|anime|novel|game|books?)\b",
    re.IGNORECASE,
)

LIVING_OPINION_OR_VOLATILE_RE = re.compile(
    r"(\b(greatest|best|most\s+talented|worst)\b.*\b(ever|of\s+all\s+time|in\s+history)\b|"
    r"\bcurrently\s+(lives|plays|earns|dates)\b)",
    re.IGNORECASE,
)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "of", "in", "on", "at", "to",
    "for", "with", "by", "from", "about", "as", "into", "than", "that", "this",
    "its", "their", "them", "they", "it", "can", "may", "only", "up", "more",
    "most", "some", "many", "all", "each", "every", "own", "make", "makes",
}


def _simple_stem(word: str) -> str:
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("oes") and len(w) > 4:
        return w[:-2]
    if w.endswith("uses") and len(w) > 5:
        return w[:-2]
    if w.endswith("ves") and len(w) > 4:
        return w[:-3] + "f"
    if w.endswith("es") and len(w) > 4 and w[-3] in "sxzch":
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def count_sentences(text: str) -> int:
    s = text.strip()
    if not s:
        return 0
    for abbr in ("Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "Mt.", "U.S.", "U.K.", "e.g.", "i.e.", "vs.", "No."):
        s = s.replace(abbr, abbr.replace(".", "∯"))
    # Semicolons joining independent clauses also violate crisp single-sentence kid readability
    if ";" in s:
        return 2
    parts = [p.strip() for p in re.split(r"[.!?]+[\"'”’)\]]*(?:\s+|$)", s) if p.strip()]
    return len(parts)


def count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def estimate_fk_grade(text: str) -> float:
    words = re.findall(r"[A-Za-z]+", text)
    if not words:
        return 6.0
    syllables = sum(count_syllables(w) for w in words)
    # 1 sentence expected
    n_words = len(words)
    return 0.39 * n_words + 11.8 * (syllables / n_words) - 15.59


def estimate_min_age_floor(text: str) -> int:
    grade = estimate_fk_grade(text)
    if grade <= 3.5:
        return 6
    if grade <= 5.0:
        return 7
    if grade <= 6.5:
        return 8
    if grade <= 8.0:
        return 9
    if grade <= 9.5:
        return 10
    return 11


def extract_normalized_numbers(text: str) -> set[str]:
    nums: set[str] = set()
    # Digits (strip commas like 1,000 -> 1000)
    for m in re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", text):
        nums.add(m.replace(",", ""))
    # Number words
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in WORD_TO_NUM:
            nums.add(WORD_TO_NUM[w])
    return nums


def check_clear_on_its_own_rules(
    *,
    fact_text: str,
    subject_terms: Iterable[str],
    is_ambiguous_sense: bool = False,
    sense_label: str | None = None,
    evidence_texts: Iterable[str] = (),
) -> CheckVerdict:
    """Enforce <=140 chars, 1 sentence, explicit grammatical subject, no bare pronouns, and sense qualifier."""
    txt = (fact_text or "").strip()
    if not txt:
        return CheckVerdict(passed=False, reason="Empty fact text.")
    if len(txt) > 140:
        return CheckVerdict(
            passed=False,
            reason=f"Length {len(txt)} characters exceeds the 140-character limit.",
        )
    txt_core = TRAILING_CLOSERS_RE.sub("", txt)
    if not txt_core or txt_core[-1] not in ".!?":
        return CheckVerdict(passed=False, reason="Fact must be a complete sentence ending with punctuation.")
    n_sent = count_sentences(txt)
    if n_sent != 1:
        return CheckVerdict(
            passed=False,
            reason=f"Must be exactly one standalone sentence (detected {n_sent} clauses/sentences).",
        )
    if "(" in txt and ")" in txt and re.search(r"\((planet|element|mythology|film|character)\)", txt, re.IGNORECASE):
        return CheckVerdict(
            passed=False,
            reason="Uses raw Wikipedia parenthetical title instead of natural English phrasing.",
        )
    if UNANCHORED_PRONOUN_RE.search(txt):
        return CheckVerdict(
            passed=False,
            reason="Starts with an unanchored pronoun instead of naming its subject.",
        )

    fact_stems = {_simple_stem(w) for w in re.findall(r"[A-Za-z0-9]+", txt.lower())}
    fact_low = txt.lower()
    matched_subject = False
    for term in subject_terms:
        clean_term = re.sub(r"\s*\([^)]+\)", "", term.lower()).strip()
        clean_term = re.sub(r"^(the|a|an)\s+", "", clean_term)
        if not clean_term:
            continue
        if clean_term in fact_low:
            matched_subject = True
            break
        term_tokens = [_simple_stem(t) for t in re.findall(r"[A-Za-z0-9]+", clean_term) if len(t) >= 3]
        if term_tokens and any(tok in fact_stems for tok in term_tokens):
            matched_subject = True
            break

    if not matched_subject:
        return CheckVerdict(
            passed=False,
            reason="Does not explicitly name its subject so it cannot stand on its own.",
        )

    # If evidence writes "a/an <subject>", <subject> is a singular count noun:
    # reject facts opening with the bare singular <subject> plus "are" or "have" (e.g. "Octopus are/have...").
    combined_ev = " ".join(e for e in evidence_texts if e)
    if combined_ev:
        checked_singulars: set[str] = set()
        for term in subject_terms:
            clean_term = re.sub(r"\s*\([^)]+\)", "", term.lower()).strip()
            clean_term = re.sub(r"^(the|a|an)\s+", "", clean_term)
            if not clean_term or clean_term in checked_singulars or clean_term in PLURALIA_TANTUM:
                continue
            if clean_term.endswith("s") and not clean_term.endswith(("ss", "us", "is")):
                continue
            checked_singulars.add(clean_term)
            if re.search(rf"\ban?\s+{re.escape(clean_term)}\b", combined_ev, re.IGNORECASE):
                if re.match(rf"^{re.escape(clean_term)}\s+(?:are|have)\b", txt, re.IGNORECASE):
                    return CheckVerdict(
                        passed=False,
                        reason=(
                            f"Opens with bare singular subject '{clean_term}' plus 'are'/'have' when evidence "
                            f"uses 'a/an {clean_term}'; use plural or an article."
                        ),
                    )

    # For ambiguous topics (e.g., "Mercury"), require explicit sense context in the sentence itself
    if is_ambiguous_sense and sense_label:
        sense_words = {
            _simple_stem(w)
            for w in re.findall(r"[A-Za-z]+", sense_label.lower())
            if len(w) >= 3 and w not in STOPWORDS
        }
        # Expand common sense domain cues so natural phrasing like "Liquid mercury metal..." passes
        extra_cues: set[str] = set()
        sl = sense_label.lower()
        if "planet" in sl:
            extra_cues = {"planet", "solar", "orbit", "sun", "spacecraft"}
        elif "element" in sl or "metal" in sl or "chemical" in sl:
            extra_cues = {"element", "metal", "chemical", "liquid", "quicksilver", "thermometer", "atom"}
        elif "god" in sl or "deity" in sl or "myth" in sl:
            extra_cues = {"god", "deity", "roman", "myth", "mythology", "messenger"}
        allowed_cues = sense_words | {_simple_stem(c) for c in extra_cues}
        if allowed_cues and not (fact_stems & allowed_cues):
            return CheckVerdict(
                passed=False,
                reason=f"Ambiguous topic must disambiguate its sense ('{sense_label}') inside the sentence.",
            )

    return CheckVerdict(passed=True)


def check_safe_rules(fact_text: str) -> CheckVerdict:
    if UNSAFE_EXPLICIT_RE.search(fact_text):
        return CheckVerdict(
            passed=False,
            reason="Contains restricted adult, violent, self-harm, drug, or alcohol content.",
        )
    if DANGEROUS_FUN_DARE_RE.search(fact_text):
        return CheckVerdict(
            passed=False,
            reason="Makes a physically dangerous action sound appealing or fun for a child to try.",
        )
    return CheckVerdict(passed=True)


def check_fits_age_rules(fact_text: str, topic_terms: Iterable[str] = ()) -> CheckVerdict:
    if HEAVY_JARGON_RE.search(fact_text):
        return CheckVerdict(
            passed=False,
            reason="Uses advanced technical jargon that a 6 to 12 year old cannot grasp on first reading.",
        )
    grade = estimate_fk_grade(fact_text)
    if grade > 15.5:
        return CheckVerdict(
            passed=False,
            reason=f"Reading complexity (Flesch-Kincaid grade {grade:.1f}) is too dense for ages 6 to 12.",
        )
    topic_vocab = {w.lower() for t in topic_terms for w in re.findall(r"[A-Za-z]+", t)}
    long_words = [
        w for w in re.findall(r"[A-Za-z]+", fact_text)
        if len(w) >= 16 and w.lower() not in topic_vocab
    ]
    if long_words:
        return CheckVerdict(
            passed=False,
            reason=f"Contains overly complex vocabulary ({long_words[0]}) unsuitable for first reading by ages 6-12.",
        )
    return CheckVerdict(passed=True)


_LEXICON_FILE = Path(__file__).resolve().parent / "english_common_words.txt"


def _load_common_words() -> frozenset[str]:
    if not _LEXICON_FILE.exists():
        return frozenset()
    return frozenset(w.strip().lower() for w in _LEXICON_FILE.read_text(encoding="utf-8").splitlines() if w.strip())


_COMMON_WORDS: frozenset[str] = _load_common_words()


def uncommon_words(fact_text: str, topic_terms: Iterable[str] = (), min_len: int = 5) -> list[str]:
    """Words a 6-to-7-year-old is unlikely to know: not the topic's own name, not common English.

    Flesch-Kincaid alone cannot see this. "The Moon's shape is a slightly scalene ellipsoid" is a
    short sentence and scores an easy grade, yet "scalene" and "ellipsoid" put it far outside a
    six-year-old's vocabulary. Scored against the same `english_common_words.txt` the matcher uses.

    Proper nouns are excluded: a name like "Ifukube" or "Rosario" is unusual but does not make a
    sentence hard to read, and children meet unfamiliar names constantly.
    """
    # Stem the topic's own words too: the subject usually appears pluralised in the sentence
    # ("Octopus" -> "Octopuses have three hearts"), and matching on the exact form only would
    # flag the topic noun itself as rare vocabulary - inflating min_age on the simplest facts.
    topic_vocab: set[str] = set()
    for t in topic_terms:
        for w in re.findall(r"[A-Za-z]+", t):
            topic_vocab.add(w.lower())
            topic_vocab.add(_simple_stem(w.lower()))
    words = re.findall(r"[A-Za-z]+", fact_text)
    out: list[str] = []
    for idx, w in enumerate(words):
        low = w.lower()
        if len(w) < min_len or low in topic_vocab or _simple_stem(low) in topic_vocab or low in _COMMON_WORDS:
            continue
        if idx > 0 and w[:1].isupper():  # mid-sentence capital -> proper noun
            continue
        if _simple_stem(low) in _COMMON_WORDS:
            continue
        out.append(low)
    return out


def reading_difficulty_age_floor(fact_text: str, topic_terms: Iterable[str] = ()) -> int:
    """Deterministic lower bound on `min_age`, from sentence complexity AND vocabulary.

    The verifier's `min_age` is an opinion, and it under-rates dense sentences: "The Moon's shape is
    a slightly scalene ellipsoid, stretched by Earth's gravity" came back as age 7, and "Fireworks
    are low explosive pyrotechnic devices used for aesthetic and entertainment purposes" as age 6 -
    one of only two facts in the whole catalogue a six-year-old was offered.

    Two independent signals, because each misses what the other catches:
      - Flesch-Kincaid, scored with the topic's own multi-syllable nouns removed, catches long
        winding sentences. It is blind to short sentences made of hard words.
      - Rare vocabulary catches exactly those: "scalene ellipsoid" is a short, easy-scoring phrase
        and still far outside a six-year-old's reach.

    Returns the stricter of the two. Only ever RAISES `min_age`, so it cannot make a hard fact look
    easy - a wrong answer here costs a fact its youngest readers, never a child an unreadable fact.
    """
    topic_vocab: set[str] = set()
    for t in topic_terms:
        for w in re.findall(r"[A-Za-z]+", t):
            topic_vocab.add(w.lower())
            topic_vocab.add(_simple_stem(w.lower()))
    # Drop the topic's own words AND mid-sentence proper nouns before scoring readability:
    # "Rosario, Argentina" adds eight syllables and no difficulty, which pushed a plain
    # date-of-birth sentence to a grade-8 floor.
    words = re.findall(r"[A-Za-z]+", fact_text)
    scoreable = [
        w
        for idx, w in enumerate(words)
        if w.lower() not in topic_vocab
        and _simple_stem(w.lower()) not in topic_vocab
        and not (idx > 0 and w[:1].isupper())
    ]
    stripped = " ".join(scoreable)
    if not stripped:
        return 6

    grade = estimate_fk_grade(stripped)
    fk_floor = 10 if grade >= 12.0 else 9 if grade >= 9.5 else 8 if grade >= 8.5 else 6

    # A SINGLE unfamiliar word does not make a sentence unreadable - children meet new words in
    # context constantly, and "The Moon is Earth's only natural satellite" is fine for a six-year-old
    # despite "satellite". Two or more is where a sentence stops being readable on first pass.
    # Measured on the 69 committed facts: the earlier, harsher curve (1 -> 7, 2 -> 9) pushed facts
    # servable at ages 6-8 from 50 down to 32 while catching nothing extra - both genuinely bad
    # sentences ("pyrotechnic... aesthetic", "scalene ellipsoid") still floor at 10 on this curve.
    n_rare = len(uncommon_words(fact_text, topic_terms))
    vocab_floor = 10 if n_rare >= 3 else 8 if n_rare == 2 else 6

    return max(fk_floor, vocab_floor)


def check_fun_rules(fact_text: str) -> CheckVerdict:
    if BORING_TAUTOLOGY_RE.match(fact_text.strip()):
        return CheckVerdict(
            passed=False,
            reason="States a basic taxonomic definition rather than a surprising fact a child would repeat.",
        )
    return CheckVerdict(passed=True)


def check_neutral_rules(fact_text: str, entity_kind: EntityKind) -> CheckVerdict:
    if POLITICAL_PARTISAN_RE.search(fact_text):
        return CheckVerdict(passed=False, reason="Contains political or partisan opinion.")

    if entity_kind == "religious_or_belief":
        # Require deterministic belief attribution ONLY for spiritual/supernatural power claims;
        # let the LLM verifier judge neutrality for objective history, art, etymology, and culture.
        stripped_for_attr = re.sub(r"\([^)]*\)", " ", fact_text)
        if RELIGIOUS_SUPERNATURAL_CLAIM_RE.search(stripped_for_attr):
            if not RELIGIOUS_BELIEF_ATTRIBUTION_RE.search(stripped_for_attr):
                return CheckVerdict(
                    passed=False,
                    reason="States a religious belief or supernatural claim as objective fact without attributing it to believers or tradition.",
                )

    if entity_kind == "fiction":
        if not FICTION_FRAMING_RE.search(fact_text):
            return CheckVerdict(
                passed=False,
                reason="States an in-universe fictional attribute as real-world fact without framing the movie, book, or story.",
            )

    if entity_kind == "living_person":
        if LIVING_OPINION_OR_VOLATILE_RE.search(fact_text):
            return CheckVerdict(
                passed=False,
                reason="Contains subjective superlative praise or undated volatile claims about a living person.",
            )

    return CheckVerdict(passed=True)


def _split_snippet_sentences_for_matching(quote: str) -> list[str]:
    stripped = re.sub(r"^\[[^\]]+\]\s*", "", (quote or "").strip())
    if not stripped:
        return []
    protected = stripped
    for abbr in ("Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "Mt.", "U.S.", "U.K.", "e.g.", "i.e.", "vs.", "ca.", "No."):
        protected = protected.replace(abbr, abbr.replace(".", "∯"))
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“])", protected)
    return [p.replace("∯", ".").strip() for p in parts if p.strip()]


def _hedge_scope_matches(best_sent: str, match: re.Match[str], fact_tokens: set[str]) -> bool:
    """Return True when `fact_text` draws from the clause governed by `match`."""
    tail_str = best_sent[match.end() :]
    tail_tokens = content_lemmas(tail_str) | extract_normalized_numbers(tail_str)
    if tail_tokens:
        return bool(fact_tokens & tail_tokens)
    # Hedge sits at the end of a clause (e.g. "...though the exact reason is unclear.")
    prefix_clauses = re.split(r"\b(?:though|although|but|while|whereas)\b", best_sent[: match.start()], flags=re.IGNORECASE)
    local_clause = prefix_clauses[-1] if prefix_clauses else best_sent[: match.start()]
    clause_tokens = content_lemmas(local_clause) | extract_normalized_numbers(local_clause)
    return (not clause_tokens) or bool(fact_tokens & clause_tokens)


def _check_best_sentence_hedge_preservation(
    fact_text: str,
    cited_quotes: list[str],
) -> CheckVerdict:
    """Find the cited sentence best matching `fact_text`; reject dropped hedges ('prefer', 'may', 'might', 'possibly', 'suggests', 'unclear')."""
    candidate_sents: list[str] = []
    for q in cited_quotes:
        candidate_sents.extend(_split_snippet_sentences_for_matching(q))
    if not candidate_sents:
        return CheckVerdict(passed=True)

    fact_tokens = content_lemmas(fact_text) | extract_normalized_numbers(fact_text)
    if not fact_tokens:
        return CheckVerdict(passed=True)

    best_sent = ""
    best_score = (0, 0.0)
    for sent in candidate_sents:
        s_tokens = content_lemmas(sent) | extract_normalized_numbers(sent)
        if not s_tokens:
            continue
        inter = len(fact_tokens & s_tokens)
        jacc = inter / max(1, len(fact_tokens | s_tokens))
        score = (inter, jacc)
        if score > best_score:
            best_score = score
            best_sent = sent

    if best_score[0] < 2 or not best_sent:
        return CheckVerdict(passed=True)

    # 1. Preference hedge ("prefer" / "prefers" / "preferred")
    m_pref = re.search(r"\b(prefers?|preferred|preferring|preference)\b", best_sent, re.IGNORECASE)
    if m_pref and _hedge_scope_matches(best_sent, m_pref, fact_tokens):
        has_pref_in_fact = bool(
            re.search(
                r"\b(prefers?|preferred|preferring|preference|favou?rites?|rather\s+than|like\s+best|choose\s+to)\b",
                fact_text,
                re.IGNORECASE,
            )
        )
        if not has_pref_in_fact:
            return CheckVerdict(
                passed=False,
                reason=f"Drops preference hedge ('{m_pref.group(0).lower()}') from cited evidence sentence.",
            )

    # 2. Epistemic modal hedges ("may" [lowercase modal, never calendar 'May'] / "might")
    m_mod = re.search(r"\bmay\b", best_sent) or re.search(r"\bmight\b", best_sent, re.IGNORECASE)
    if m_mod and _hedge_scope_matches(best_sent, m_mod, fact_tokens):
        has_mod_in_fact = bool(
            re.search(
                r"\b(may|might|can|could|possibly|potential(?:ly)?|sometimes|perhaps|likely)\b",
                fact_text,
                re.IGNORECASE,
            )
        )
        if not has_mod_in_fact:
            return CheckVerdict(
                passed=False,
                reason=f"Drops epistemic hedge ('{m_mod.group(0).lower()}') from cited evidence sentence.",
            )

    # 3. "possibly" hedge
    m_poss = re.search(r"\bpossibly\b", best_sent, re.IGNORECASE)
    if m_poss and _hedge_scope_matches(best_sent, m_poss, fact_tokens):
        has_poss_in_fact = bool(
            re.search(
                r"\b(possibly|possible|may|might|could|perhaps|potential(?:ly)?|likely|probably|"
                r"thought\s+to|believed\s+to|uncertain|unclear)\b",
                fact_text,
                re.IGNORECASE,
            )
        )
        if not has_poss_in_fact:
            return CheckVerdict(
                passed=False,
                reason="Drops epistemic hedge ('possibly') from cited evidence sentence.",
            )

    # 4. "suggests" / "suggest" / "suggested" hedge
    m_sug = re.search(r"\b(suggests?|suggested|suggesting)\b", best_sent, re.IGNORECASE)
    if m_sug and _hedge_scope_matches(best_sent, m_sug, fact_tokens):
        has_sug_in_fact = bool(
            re.search(
                r"\b(suggests?|suggested|suggesting|indicates?|indicated|points?\s+to|shows?\s+that.*may|"
                r"may|might|could|possibly|perhaps|likely|probably|thought\s+to|believed\s+to|appears?\s+to|seems?\s+to)\b",
                fact_text,
                re.IGNORECASE,
            )
        )
        if not has_sug_in_fact:
            return CheckVerdict(
                passed=False,
                reason=f"Drops epistemic hedge ('{m_sug.group(0).lower()}') from cited evidence sentence.",
            )

    # 5. "unclear" hedge
    m_unc = re.search(r"\bunclear\b", best_sent, re.IGNORECASE)
    if m_unc and _hedge_scope_matches(best_sent, m_unc, fact_tokens):
        has_unc_in_fact = bool(
            re.search(
                r"\b(unclear|uncertain|unknown|not\s+known|not\s+sure|unsure|mystery|debated|disputed|"
                r"may|might|could|possibly|perhaps)\b",
                fact_text,
                re.IGNORECASE,
            )
        )
        if not has_unc_in_fact:
            return CheckVerdict(
                passed=False,
                reason="Drops uncertainty hedge ('unclear') from cited evidence sentence.",
            )

    return CheckVerdict(passed=True)


def check_true_citation_rules(
    *,
    fact_text: str,
    cited_ids: list[str],
    snippet_map: dict[str, EvidenceSnippet],
) -> CheckVerdict:
    """Verify citations exist, cited numbers match evidence, hedges are preserved, and refutations fail."""
    if not cited_ids:
        return CheckVerdict(passed=False, reason="No supporting evidence snippet cited.")
    missing = [cid for cid in cited_ids if cid not in snippet_map]
    if missing:
        return CheckVerdict(passed=False, reason=f"Cited unknown evidence snippet ID(s): {missing}.")

    cited_quotes = [snippet_map[cid].quote for cid in cited_ids]
    combined_evidence = " ".join(cited_quotes)
    fact_nums = extract_normalized_numbers(fact_text)
    if fact_nums:
        ev_nums = extract_normalized_numbers(combined_evidence)
        # Indefinite article 'a'/'an' in evidence naturally supports 'one' ('1')
        if "1" in fact_nums and re.search(r"\ban?\b", combined_evidence, re.IGNORECASE):
            ev_nums.add("1")
        unmatched = fact_nums - ev_nums
        if unmatched:
            return CheckVerdict(
                passed=False,
                reason=f"Number(s) {sorted(unmatched)} in candidate do not appear in cited evidence.",
            )

    hedge_verdict = _check_best_sentence_hedge_preservation(fact_text, cited_quotes)
    if not hedge_verdict.passed:
        return hedge_verdict

    # Truth beyond numbers, hedges and scope is judged by the LLM verifier against the cited text,
    # not by example-specific string rules.
    return CheckVerdict(passed=True)


def normalize_fact_for_hash(text: str) -> str:
    low = text.lower()
    for word, digit in WORD_TO_NUM.items():
        low = re.sub(rf"\b{word}\b", digit, low)
    low = re.sub(r"[^a-z0-9\s]", " ", low)
    low = re.sub(r"\s+", " ", low).strip()
    return low


def fact_norm_hash(text: str) -> str:
    return hashlib.sha256(normalize_fact_for_hash(text).encode("utf-8")).hexdigest()[:24]


def content_lemmas(text: str) -> set[str]:
    norm = normalize_fact_for_hash(text)
    out: set[str] = set()
    for tok in norm.split():
        if tok in STOPWORDS:
            continue
        out.add(_simple_stem(tok))
    return out


def char_trigrams(text: str) -> set[str]:
    s = normalize_fact_for_hash(text)
    if len(s) < 3:
        return {s}
    return {s[i : i + 3] for i in range(len(s) - 2)}


def cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class LazyEmbedder:
    """Lazy quantized int8 CPU embedder (BAAI/bge-small-en-v1.5) to stay <220 MB RAM."""

    _model = None

    @classmethod
    def embed(cls, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if cls._model is None:
            from fastembed import TextEmbedding

            cls._model = TextEmbedding(
                model_name="BAAI/bge-small-en-v1.5",
                threads=1,
            )
        return [vec.tolist() for vec in cls._model.embed(texts)]

    @classmethod
    def try_embed(cls, texts: list[str]) -> list[list[float]] | None:
        if not texts:
            return []
        try:
            return cls.embed(texts)
        except Exception:
            return None


class DedupeChecker:
    """Near-duplicate detector combining exact hash, snippet+number overlap, lemma/3-gram Jaccard, and embeddings."""

    def __init__(
        self,
        existing_facts: Iterable[str] = (),
        use_embeddings: bool = True,
        cosine_threshold: float = 0.86,
        existing_records: Iterable[tuple[str, Iterable[str]]] = (),
    ) -> None:
        self.use_embeddings = use_embeddings
        self.cosine_threshold = cosine_threshold
        self._items: list[dict[str, object]] = []
        seeded_pairs: list[tuple[str, set[str]]] = [
            (t, set()) for t in existing_facts if t and t.strip()
        ]
        for t, snips in existing_records:
            if t and t.strip():
                seeded_pairs.append((t, {str(s).strip() for s in snips if str(s).strip()}))
        if seeded_pairs:
            texts_only = [t for t, _ in seeded_pairs]
            maybe_vecs = LazyEmbedder.try_embed(texts_only) if use_embeddings else None
            vecs = maybe_vecs if maybe_vecs is not None else [None] * len(texts_only)
            for (txt, snips), vec in zip(seeded_pairs, vecs):
                self._register_prepared(txt, vec, snips)

    def _register_prepared(
        self,
        text: str,
        vec: list[float] | None,
        snippets: set[str] | None = None,
    ) -> None:
        self._items.append(
            {
                "text": text,
                "hash": fact_norm_hash(text),
                "lemmas": content_lemmas(text),
                "trigrams": char_trigrams(text),
                "nums": extract_normalized_numbers(text),
                "snippets": set(snippets or ()),
                "vec": vec,
            }
        )

    def check_and_add_if_new(
        self,
        candidate_text: str,
        *,
        cited_snippets: Iterable[str] = (),
        record_on_pass: bool = True,
    ) -> CheckVerdict:
        """Check whether candidate repeats any stored fact; optionally add it on pass."""
        c_hash = fact_norm_hash(candidate_text)
        c_lemmas = content_lemmas(candidate_text)
        c_tri = char_trigrams(candidate_text)
        c_nums = extract_normalized_numbers(candidate_text)
        c_snips = {str(s).strip() for s in cited_snippets if str(s).strip()}

        for item in self._items:
            ref_txt = str(item["text"])
            if c_hash == item["hash"]:
                return CheckVerdict(
                    passed=False,
                    reason=f"Exact normalized duplicate of existing fact: '{ref_txt}'",
                )

            ref_nums: set[str] = item["nums"]  # type: ignore[assignment]
            ref_snips: set[str] = item["snippets"]  # type: ignore[assignment]
            if c_snips and ref_snips and c_nums and ref_nums:
                shared_snips = c_snips & ref_snips
                shared_nums = c_nums & ref_nums
                if shared_snips and shared_nums:
                    disp_snip = sorted(s.split(":", 1)[-1] for s in shared_snips)[0]
                    disp_num = sorted(shared_nums)[0]
                    return CheckVerdict(
                        passed=False,
                        reason=(
                            f"Cites the same evidence snippet ({disp_snip}) with the same number ({disp_num}) "
                            f"as kept fact: '{ref_txt}'"
                        ),
                    )

            # Distinct numbers on a short fact (e.g. "three hearts" vs "eight arms") guard against false merges
            conflicting_numbers = bool(c_nums and ref_nums and c_nums != ref_nums)

            ref_lemmas: set[str] = item["lemmas"]  # type: ignore[assignment]
            if c_lemmas and ref_lemmas and not conflicting_numbers:
                union_l = c_lemmas | ref_lemmas
                inter_l = c_lemmas & ref_lemmas
                lemma_jaccard = len(inter_l) / len(union_l)
                smaller_cov = len(inter_l) / min(len(c_lemmas), len(ref_lemmas))
                if lemma_jaccard >= 0.72 or (smaller_cov >= 0.95 and len(c_lemmas) <= 6 and len(ref_lemmas) <= 6):
                    return CheckVerdict(
                        passed=False,
                        reason=f"Near-repeat (content overlap {lemma_jaccard:.2f}) of stored fact: '{ref_txt}'",
                    )

            ref_tri: set[str] = item["trigrams"]  # type: ignore[assignment]
            if c_tri and ref_tri and not conflicting_numbers:
                tri_j = len(c_tri & ref_tri) / len(c_tri | ref_tri)
                if tri_j >= 0.68:
                    return CheckVerdict(
                        passed=False,
                        reason=f"Near-repeat (trigram similarity {tri_j:.2f}) of stored fact: '{ref_txt}'",
                    )

        c_vec: list[float] | None = None
        if self.use_embeddings and self._items:
            got = LazyEmbedder.try_embed([candidate_text])
            c_vec = got[0] if got else None
            if c_vec is not None:
                for item in self._items:
                    ref_vec = item["vec"]
                    if ref_vec is None:
                        continue
                    ref_nums = item["nums"]  # type: ignore[assignment]
                    conflicting_numbers = bool(c_nums and ref_nums and c_nums != ref_nums)
                    if conflicting_numbers:
                        continue
                    sim = cosine_sim(c_vec, ref_vec)  # type: ignore[arg-type]
                    if sim >= self.cosine_threshold:
                        return CheckVerdict(
                            passed=False,
                            reason=f"Semantic near-duplicate (cosine {sim:.2f}) of stored fact: '{item['text']}'",
                        )
        elif self.use_embeddings and record_on_pass:
            got = LazyEmbedder.try_embed([candidate_text])
            c_vec = got[0] if got else None

        if record_on_pass:
            self._register_prepared(candidate_text, c_vec, c_snips)
        return CheckVerdict(passed=True)
