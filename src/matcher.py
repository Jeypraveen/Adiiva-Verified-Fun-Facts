"""Indexed natural topic matcher for Part 2 Fetch (<0.3 ms, zero LLM calls).

Handles all four matching cases required by docs/requirements.md Section 4:
1. Plurals & articles ("volcanoes" -> volcano, "the moon" -> moon, "cows" -> cow).
2. Synonyms & everyday names ("cow" -> cattle, "quicksilver" -> mercury element).
3. Misspellings, including 1-letter errors in short 3-4 letter words ("cwo" -> cow,
   "mon" -> moon, "octupus" -> octopus), via a SymSpell symmetric-delete hash index
   (O(L^2) hash lookups, zero linear scan across the alias vocabulary), guarded by
   a distinct valid-word lexicon so uncatalogued real topics ("bat", "dog", "sun")
   return an immediate clean miss instead of falsely matching "cat" or "cow".
4. Ambiguous names ("Mercury" -> planet, element, mythology senses), supporting
   optional caller sense filtering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from rapidfuzz.distance import DamerauLevenshtein

from src.evidence import normalize_query_term, singularize_query_term

# Compact lexicon of common short English nouns (3-4 chars) used as a guard on
# edit-distance-1 fuzzy matching so a query for an uncatalogued real topic like
# "bat", "dog", "car", or "sun" takes the fast miss path instead of autocorrecting
# to a 1-edit neighbour like "cat" or "cow".
COMMON_DISTINCT_SHORT_WORDS: frozenset[str] = frozenset(
    {
        "ant", "ape", "art", "ash", "bat", "bay", "bee", "bird", "boat", "bone",
        "book", "bear", "bull", "bus", "cake", "calf", "car", "cat", "cave", "clay",
        "coal", "cod", "coin", "cold", "corn", "cow", "crab", "crow", "deer", "dog",
        "dove", "drum", "duck", "dust", "ear", "eel", "egg", "elk", "elm", "emu",
        "eye", "farm", "fern", "fig", "fire", "fish", "flag", "flea", "fog", "food",
        "foot", "fox", "frog", "game", "gas", "gem", "goat", "gold", "goose", "gum",
        "hail", "hare", "hawk", "heat", "hen", "hill", "hive", "hog", "ice", "ink",
        "iron", "jade", "jaw", "jay", "jazz", "jet", "kelp", "king", "kite", "kiwi",
        "lake", "lamb", "lava", "leaf", "lead", "lion", "lynx", "map", "mars", "milk",
        "mint", "mist", "mole", "moon", "moss", "moth", "mud", "mule", "newt", "oak",
        "oat", "oil", "orca", "ore", "owl", "ox", "oxen", "palm", "pear", "peat",
        "pig", "pine", "plum", "pond", "pony", "puma", "rain", "ram", "rat", "ray",
        "reef", "rice", "ring", "road", "rock", "rose", "ruby", "rust", "rye", "salt",
        "sand", "seal", "seed", "ship", "silk", "skin", "sky", "slug", "snow", "soap",
        "soil", "song", "soup", "star", "stem", "sun", "swan", "tea", "tide", "tin",
        "toad", "tree", "tuna", "vole", "wasp", "wave", "wax", "web", "wind", "wolf",
        "wood", "wool", "worm", "yak", "yew", "zebu", "zinc",
    }
)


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


@dataclass
class MatchResult:
    matched_topic_ids: list[str] = field(default_factory=list)
    match_strategy: str = "miss"  # "exact_alias" | "stemmed_alias" | "fuzzy_symspell" | "miss"
    matched_alias: str | None = None
    ambiguous: bool = False
    available_senses: list[str] = field(default_factory=list)


class TopicMatcher:
    """In-RAM exact + plural-stemmed + SymSpell delete-indexed topic resolver."""

    def __init__(
        self,
        alias_to_topic_ids: dict[str, list[str]],
        topic_sense_labels: dict[str, str | None],
        max_delete_distance: int = 2,
    ) -> None:
        self.max_delete_distance = max_delete_distance
        self.topic_sense_labels = dict(topic_sense_labels)
        self.exact_map: dict[str, list[str]] = {}
        self.delete_index: dict[str, set[str]] = {}

        for raw_alias, tids in alias_to_topic_ids.items():
            for variant in {normalize_alias_key(raw_alias), singularize_query_term(normalize_alias_key(raw_alias))}:
                if not variant:
                    continue
                bucket = self.exact_map.setdefault(variant, [])
                for tid in tids:
                    if tid not in bucket:
                        bucket.append(tid)

        # Build SymSpell symmetric-delete hash index across all normalized aliases
        for alias_key in self.exact_map:
            if len(alias_key) < 3:
                continue
            dist_cap = 1 if len(alias_key) <= 4 else self.max_delete_distance
            for d_str in _generate_deletes(alias_key, dist_cap):
                self.delete_index.setdefault(d_str, set()).add(alias_key)

    def match(self, raw_query: str, *, sense_filter: str | None = None) -> MatchResult:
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

        # 3. SymSpell delete-indexed fuzzy lookup (handles 1-letter typos in short 3-4 char words!)
        if len(sing) < 3:
            return MatchResult()

        # Valid-word guard on 3-4 letter queries: never turn uncatalogued "bat" into "cat"
        if len(sing) <= 4 and (norm in COMMON_DISTINCT_SHORT_WORDS or sing in COMMON_DISTINCT_SHORT_WORDS):
            return MatchResult()

        q_dist_cap = 1 if len(sing) <= 4 else self.max_delete_distance
        candidate_aliases: set[str] = set()
        for q_del in _generate_deletes(sing, q_dist_cap):
            hits = self.delete_index.get(q_del)
            if hits:
                candidate_aliases.update(hits)

        best_alias: str | None = None
        best_key: tuple[int, float, int] | None = None

        for cand_alias in candidate_aliases:
            max_allowed = self._allowed_distance(sing, cand_alias)
            if abs(len(sing) - len(cand_alias)) > max_allowed:
                continue
            dist = DamerauLevenshtein.distance(sing, cand_alias)
            if dist > max_allowed:
                continue
            max_len = max(len(sing), len(cand_alias))
            sim = 1.0 - (dist / max_len)
            if max_len >= 5 and sim < 0.70:
                continue
            # Prefer smallest edit distance, highest normalized similarity, and same first character
            first_char_penalty = 0 if sing[0] == cand_alias[0] else 1
            rank_key = (dist, first_char_penalty, -sim)
            if best_key is None or rank_key < best_key:  # type: ignore[operator]
                best_key = rank_key  # type: ignore[assignment]
                best_alias = cand_alias

        if best_alias is not None:
            return self._finalize(self.exact_map[best_alias], "fuzzy_symspell", best_alias, sense_filter)

        return MatchResult()

    @staticmethod
    def _allowed_distance(query: str, alias: str) -> int:
        min_len = min(len(query), len(alias))
        if min_len <= 4:
            return 1
        return 2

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
