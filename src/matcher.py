"""Indexed natural topic matcher for Part 2 Fetch (<0.3 ms, zero LLM calls).

Handles all four matching cases required by docs/requirements.md Section 4:
1. Plurals & articles ("volcanoes" -> volcano, "the moon" -> moon, "cows" -> cow).
2. Synonyms & everyday names ("cow", "bull" -> cattle; "quicksilver" -> mercury element;
   "messi", "leo messi" -> Lionel Messi; "vinayaka" -> Ganesha).
3. Misspellings, including 1-letter errors in short 3-4 letter words ("cwo" -> cow,
   "mon" -> moon, "octupus" -> octopus), via a SymSpell symmetric-delete hash index
   guarded by:
     (a) a corpus-ranked common English word lexicon (`english_common_words.txt`) so real
         uncatalogued English words take the fast miss path instead of autocorrecting, and
     (b) general edit-distance geometry (short words allow transpositions or omitted/doubled
         letters rather than arbitrary consonant substitutions; 5-char queries cap at d<=1;
         6+ char queries require >=75% normalized similarity).
4. Ambiguous names ("Mercury" -> planet, element, mythology senses), supporting
   optional caller sense filtering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from rapidfuzz.distance import DamerauLevenshtein

from src.evidence import CROSS_MYTH_PLANET_ALIASES, normalize_query_term, singularize_query_term

_LEXICON_PATH = Path(__file__).resolve().parent / "english_common_words.txt"

_FALLBACK_SHORT_WORDS: frozenset[str] = frozenset(
    {
        "ant", "ape", "art", "ash", "bat", "bay", "bee", "bird", "boat", "bone",
        "book", "bear", "bull", "bus", "cake", "calf", "car", "cat", "cave", "clay",
        "coal", "cob", "cod", "coin", "cold", "corn", "cow", "cowl", "crab", "crow",
        "deer", "dog", "dove", "drum", "duck", "dust", "ear", "eel", "egg", "elk",
        "elm", "emu", "eye", "farm", "fern", "fig", "fire", "fish", "flag", "flea",
        "fog", "food", "foot", "fox", "frog", "game", "gas", "gem", "goat", "gold",
        "goose", "gum", "hail", "hare", "hawk", "heat", "hen", "hill", "hive", "hog",
        "how", "ice", "ink", "iron", "jade", "jaw", "jay", "jazz", "jet", "kelp",
        "king", "kite", "kiwi", "lake", "lamb", "lava", "leaf", "lead", "lion", "lynx",
        "map", "mars", "meow", "mercy", "milk", "mint", "mist", "mole", "moo", "moon", "moss", "moth",
        "mud", "mule", "neigh", "newt", "noon", "oak", "oat", "oil", "oink", "orca", "ore", "owl",
        "ox", "oxen", "palm", "pear", "peat", "pig", "pine", "plum", "pond", "pony",
        "puma", "quack", "rain", "ram", "rat", "ray", "reef", "rice", "ring", "road", "roar", "rock",
        "rose", "ruby", "rust", "rye", "salt", "sand", "seal", "seed", "ship", "silk",
        "skin", "sky", "slug", "snow", "soap", "soil", "song", "soon", "soup", "star",
        "stem", "sun", "swan", "tea", "tide", "tin", "toad", "tree", "tuna", "vole",
        "wasp", "wave", "wax", "web", "wind", "wolf", "wood", "wool", "worm", "yak",
        "yew", "zebu", "zinc",
    }
)


def _load_common_english_words() -> frozenset[str]:
    words = set(_FALLBACK_SHORT_WORDS)
    if _LEXICON_PATH.exists():
        for line in _LEXICON_PATH.read_text(encoding="utf-8").splitlines():
            w = line.strip().lower()
            if w:
                words.add(w)
    return frozenset(words)


COMMON_ENGLISH_WORDS: frozenset[str] = _load_common_english_words()
# Keep backwards-compatible export name if referenced by tests
COMMON_DISTINCT_SHORT_WORDS: frozenset[str] = COMMON_ENGLISH_WORDS


_QUERY_PREFIX_FILLER_RE = re.compile(
    r"^(?:(?:give\s+me|show\s+me|tell\s+me)\s+)?(?:(?:some|fun|cool|interesting)\s+)?"
    r"(?:(?:facts?|info|information|trivia|things?\s+to\s+know)\s+(?:about|on|for|of)\s+|about\s+)",
    re.IGNORECASE,
)
_QUERY_SUFFIX_FILLER_RE = re.compile(
    r"\s+(?:fun\s+facts?|cool\s+facts?|facts?|trivia|info|information)$",
    re.IGNORECASE,
)


def strip_conversational_query_filler(raw: str) -> str:
    """Strip conversational wrappers ('facts about octopus', 'Messi facts') while preserving bare topics."""
    s = (raw or "").strip()
    s2 = _QUERY_PREFIX_FILLER_RE.sub("", s).strip()
    if s2:
        s = s2
    s3 = _QUERY_SUFFIX_FILLER_RE.sub("", s).strip()
    if s3:
        s = s3
    return s


def normalize_alias_key(raw: str) -> str:
    """Normalize punctuation, case, articles, and whitespace for alias indexing."""
    q = normalize_query_term(raw)
    q = re.sub(r"[^a-z0-9\s]", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q


def _generate_deletes(word: str, max_dist: int) -> set[str]:
    """Generate all strings obtainable by deleting 1..max_dist characters from `word`."""
    deletes: set[str] = {word}
    queue: set[str] = {word}
    for _ in range(max_dist):
        next_queue: set[str] = set()
        for item in queue:
            if len(item) <= 1:
                continue
            for idx in range(len(item)):
                candidate = item[:idx] + item[idx + 1 :]
                if candidate not in deletes:
                    deletes.add(candidate)
                    next_queue.add(candidate)
        queue = next_queue
    return deletes


def _is_plausible_typo(query: str, alias: str, dist: int) -> bool:
    """General structural typo rules preventing dense short-word neighbor collisions."""
    if dist <= 0:
        return True
    q_len, a_len = len(query), len(alias)
    min_len = min(q_len, a_len)
    max_len = max(q_len, a_len)

    # 1. Queries up to 5 characters allow at most 1 edit
    if q_len <= 5 and dist > 1:
        return False

    # 2. Short words (3-4 chars) sit in a dense English neighborhood where arbitrary
    #    1-letter consonant substitutions almost always form different real words.
    #    Accept only:
    #      (a) adjacent transposition (same character multiset, e.g. "cwo" <-> "cow"),
    #      (b) omitted or doubled existing letter preserving initial letter ("mon"/"mooon" <-> "moon"),
    #      (c) 4-letter interior slip preserving both first and last letter.
    if min_len <= 4:
        if dist != 1:
            return False
        if sorted(query) == sorted(alias):
            return True
        if q_len != a_len and query[0] == alias[0] and set(query) <= set(alias):
            return True
        if q_len == 4 and a_len == 4 and query[0] == alias[0] and query[-1] == alias[-1]:
            return True
        return False

    # 3. Medium/long words (5+ chars): require >=75% normalized similarity and either
    #    matching initial character or initial-pair transposition.
    sim = 1.0 - (dist / max_len)
    if sim < 0.75:
        return False
    if dist == 2 and query[0] != alias[0]:
        if not (q_len >= 2 and a_len >= 2 and query[0] == alias[1] and query[1] == alias[0]):
            return False
    return True


@dataclass
class MatchResult:
    matched_topic_ids: list[str] = field(default_factory=list)
    match_strategy: str = "miss"  # "exact_alias" | "stemmed_alias" | "fuzzy_symspell" | "miss"
    matched_alias: str | None = None
    ambiguous: bool = False
    available_senses: list[str] = field(default_factory=list)


class TopicMatcher:
    """Compact in-RAM exact + plural-stemmed + 1-delete/prefix2 fuzzy topic resolver (~20x lower RAM)."""

    def __init__(
        self,
        alias_to_topic_ids: dict[str, list[str]],
        topic_sense_labels: dict[str, str | None],
        max_delete_distance: int = 2,
    ) -> None:
        self.max_delete_distance = max_delete_distance
        self.topic_sense_labels = dict(topic_sense_labels)
        self.exact_map: dict[str, list[str]] = {}
        # Compact 1-delete symmetric index (catches all d<=1 edits + adjacent transpositions)
        self.delete_index: dict[str, list[str]] = {}
        # Compact 2-char initial prefix index for d==2 typos on 6+ char aliases (1-2 entries/alias)
        self.prefix2_index: dict[str, list[str]] = {}

        for raw_alias, tids in alias_to_topic_ids.items():
            norm_raw = normalize_alias_key(raw_alias)
            # Filter cross-mythology planet aliases (e.g. "hermes" on planet Mercury)
            filtered_tids = [
                tid
                for tid in tids
                if not (
                    norm_raw in CROSS_MYTH_PLANET_ALIASES
                    and "planet" in (self.topic_sense_labels.get(tid) or "").lower()
                )
            ]
            if not filtered_tids:
                continue
            for variant in {norm_raw, singularize_query_term(norm_raw)}:
                if not variant:
                    continue
                bucket = self.exact_map.setdefault(variant, [])
                for tid in filtered_tids:
                    if tid not in bucket:
                        bucket.append(tid)

        for alias_key in self.exact_map:
            if len(alias_key) < 3:
                continue
            capped_key = alias_key[:24]
            for d_str in _generate_deletes(capped_key, 1):
                self.delete_index.setdefault(d_str, []).append(alias_key)
            if self.max_delete_distance >= 2 and len(alias_key) >= 6:
                p2 = alias_key[:2]
                self.prefix2_index.setdefault(p2, []).append(alias_key)
                swapped_p2 = alias_key[1] + alias_key[0]
                if swapped_p2 != p2:
                    self.prefix2_index.setdefault(swapped_p2, []).append(alias_key)

    def match(self, raw_query: str, *, sense_filter: str | None = None) -> MatchResult:
        res = self._match_single(raw_query, sense_filter=sense_filter)
        if res.matched_topic_ids or res.match_strategy == "sense_miss":
            return res
        stripped = strip_conversational_query_filler(raw_query)
        if stripped and normalize_alias_key(stripped) != normalize_alias_key(raw_query):
            return self._match_single(stripped, sense_filter=sense_filter)
        return res

    def _match_single(self, raw_query: str, *, sense_filter: str | None = None) -> MatchResult:
        norm = normalize_alias_key(raw_query)
        if not norm:
            return MatchResult()
        sing = singularize_query_term(norm)

        # 1. O(1) exact alias lookup
        if norm in self.exact_map:
            return self._finalize(self.exact_map[norm], "exact_alias", norm, sense_filter)

        # 2. O(1) singularized plural lookup ("volcanoes" -> "volcano", "cows" -> "cow")
        if sing in self.exact_map:
            return self._finalize(self.exact_map[sing], "stemmed_alias", sing, sense_filter)

        # 3. Compact 1-delete + prefix2 fuzzy lookup
        if len(sing) < 3:
            return MatchResult()

        # Valid-word guard: if every word in the query is already a known real English word
        # (and was not found in exact_map/stemmed_alias above), it is an uncatalogued real topic,
        # NOT a misspelling of a neighbor.
        tokens = sing.split()
        if tokens and all(tok in COMMON_ENGLISH_WORDS for tok in tokens):
            return MatchResult()
        if norm in COMMON_ENGLISH_WORDS or sing in COMMON_ENGLISH_WORDS:
            return MatchResult()

        candidate_aliases: set[str] = set()
        for q_del in _generate_deletes(sing[:24], 1):
            hits = self.delete_index.get(q_del)
            if hits:
                candidate_aliases.update(hits)
        if self.max_delete_distance >= 2 and len(sing) >= 6:
            p2_hits = self.prefix2_index.get(sing[:2])
            if p2_hits:
                for cand in p2_hits:
                    if abs(len(sing) - len(cand)) <= self.max_delete_distance:
                        candidate_aliases.add(cand)

        best_alias: str | None = None
        best_key: tuple[int, int, float] | None = None

        for cand_alias in candidate_aliases:
            max_allowed = 1 if min(len(sing), len(cand_alias)) <= 5 else self.max_delete_distance
            if abs(len(sing) - len(cand_alias)) > max_allowed:
                continue
            dist = DamerauLevenshtein.distance(sing, cand_alias)
            if dist > max_allowed:
                continue
            if not _is_plausible_typo(sing, cand_alias, dist):
                continue
            sim = 1.0 - (dist / max(len(sing), len(cand_alias)))
            first_char_penalty = 0 if sing[0] == cand_alias[0] else 1
            rank_key = (dist, first_char_penalty, -sim)
            if best_key is None or rank_key < best_key:
                best_key = rank_key
                best_alias = cand_alias

        if best_alias is not None:
            return self._finalize(self.exact_map[best_alias], "fuzzy_symspell", best_alias, sense_filter)

        return MatchResult()

    def _finalize(
        self,
        topic_ids: list[str],
        strategy: str,
        matched_alias: str,
        sense_filter: str | None,
    ) -> MatchResult:
        senses = [
            self.topic_sense_labels[tid]
            for tid in topic_ids
            if self.topic_sense_labels.get(tid)
        ]
        is_ambig = len(topic_ids) > 1 or len(senses) > 1

        selected = list(topic_ids)
        if sense_filter and sense_filter.strip():
            sf = sense_filter.strip().lower()
            filtered = [
                tid
                for tid in topic_ids
                if sf in (self.topic_sense_labels.get(tid) or "").lower() or sf == tid.lower()
            ]
            selected = filtered

        return MatchResult(
            matched_topic_ids=selected,
            match_strategy=strategy if selected else "sense_miss",
            matched_alias=matched_alias,
            ambiguous=is_ambig,
            available_senses=sorted({s for s in senses if s}),
        )
