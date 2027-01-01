"""Topic resolution (Wikidata + Wikipedia) and untrusted multi-section evidence extraction.

Design choices:
1. Evidence-First RAG: retrieve full plain-text Wikipedia articles (no `exchars`
   1,200-char truncation) with pinned `lastrevid` and Wikidata QIDs BEFORE generation,
   sampling sentences across both the lead and body sections so candidates draw from
   concrete mechanisms, measurements, and behaviours rather than opening definitions.
2. Sense-Split Ambiguity: when a query like "Mercury" lands on a disambiguation
   page, split into up to 3 distinct senses (planet, chemical element, Roman deity).
3. Word-Boundary Hard-Topic Tagging: classify fiction, living people, religious/belief
   figures, places, and thin topics using Wikidata claims (P31, P570, P625) and
   strict word-boundary (`\b`) regexes (so "Manganese" never matches "manga" and
   "Los Angeles" never matches "angel").
4. Prompt-Injection Isolation: retrieved wiki text is treated strictly as untrusted
   data; structural XML/tag breakouts and control characters are neutralized before
   fencing snippets inside <untrusted_evidence_data>.
"""

from __future__ import annotations

import re
import time
import unicodedata
from typing import Any
import httpx

from src.cache import DiskCache
from src.models import EntityKind, EvidenceSnippet, ResolvedTopicSense

WIKIMEDIA_USER_AGENT = (
    "AdiivaFunFactsPrototype/1.0 (https://github.com/Jeypraveen/Adiiva-Verified-Fun-Facts; educational-research) python-httpx/0.27"
)

DISAMBIGUATION_QIDS = {"Q4167410", "Q22808320"}
HUMAN_QID = "Q5"
FICTION_QIDS = {
    "Q95074",     # fictional character
    "Q15632617",  # fictional human
    "Q15709393",  # fictional creature
    "Q30061417",  # kaiju
    "Q14897293",  # fictional entity
    "Q24856",     # film series
    "Q196600",    # media franchise
}
RELIGIOUS_QIDS = {
    "Q178885",    # deity
    "Q205985",    # goddess
    "Q11688446",  # Roman deity
    "Q22989102",  # Greek deity
    "Q113103481", # Hindu deity
    "Q235113",    # angel (religious/supernatural being)
}

FICTION_RE = re.compile(
    r"\b(fictional|kaiju|film\s+series|media\s+franchise|mythical\s+creature|"
    r"comic\s+books?|manga\s+series|anime\s+series|video\s+game\s+characters?|"
    r"superhero(?:es)?|monster\s+characters?)\b",
    re.IGNORECASE,
)
RELIGIOUS_DESC_RE = re.compile(
    r"\b(deit(?:y|ies)|pantheon|worshipped\s+deity|hindu\s+god(?:dess)?|"
    r"roman\s+god(?:dess)?|greek\s+god(?:dess)?|norse\s+god(?:dess)?|"
    r"egyptian\s+god(?:dess)?|religious\s+(?:figure|text|tradition|movement|denomination)|"
    r"religion|prophets?|bodhisattvas?|supernatural\s+being|abrahamic\s+religions?|"
    r"spiritual\s+being|scriptures?)\b",
    re.IGNORECASE,
)
RELIGIOUS_LEAD_RE = re.compile(
    r"\b(deit(?:y|ies)|pantheon|worshipped\s+deity|hindu\s+god(?:dess)?|"
    r"roman\s+god(?:dess)?|greek\s+god(?:dess)?|norse\s+god(?:dess)?|"
    r"egyptian\s+god(?:dess)?|bodhisattvas?)\b",
    re.IGNORECASE,
)
PLACE_RE = re.compile(
    r"\b(continents?|countr(?:y|ies)|sovereign\s+states?|cit(?:y|ies)|towns?|"
    r"villages?|hamlets?|civil\s+parish(?:es)?|islands?|mountains?|rivers?|"
    r"oceans?|waterfalls?|lakes?|valleys?|deserts?|canyons?|glaciers?)\b",
    re.IGNORECASE,
)

SKIP_SECTION_TITLES = frozenset(
    {
        "see also",
        "references",
        "notes",
        "citations",
        "sources",
        "footnotes",
        "bibliography",
        "further reading",
        "external links",
        "gallery",
        "discography",
        "filmography",
        "awards and nominations",
        "honours",
        "honors",
        "career statistics",
        "explanatory notes",
    }
)

# Low-priority list, statistics, regulation-by-country, and administrative sections (sampled sparingly)
LOW_PRIORITY_SECTION_RE = re.compile(
    r"\b(statistics|honou?rs|awards|accolades|list\s+of|regulations?|laws?|legislation|"
    r"by\s+country|legal\s+status|sales|economy|wealth|sponsorships?|business|tax|"
    r"controvers(?:y|ies)|classifications?|taxonomy|phylogeny|competitions|clubs)\b"
    r"|^\d{4}[–\-]\d{4}\b",
    re.IGNORECASE,
)

# Cross-mythology planet aliases that Wikidata attaches to astronomical bodies (e.g. Greek "Hermes" on planet Mercury)
CROSS_MYTH_PLANET_ALIASES = frozenset({"hermes", "aphrodite", "ares", "zeus", "kronos", "cronus", "poseidon", "hades"})


def sanitize_untrusted_text(raw: str) -> str:
    """Neutralize tag breakouts and control characters in public wiki text."""
    if not raw:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", raw)
    cleaned = cleaned.replace("<", "‹").replace(">", "›")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _split_block_sentences(block_text: str) -> list[str]:
    if not block_text:
        return []
    protected = block_text
    for abbr in ("Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "Mt.", "U.S.", "U.K.", "e.g.", "i.e.", "vs.", "ca.", "No."):
        protected = protected.replace(abbr, abbr.replace(".", "∯"))

    out: list[str] = []
    for raw_line in protected.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("=") or len(line) < 25:
            continue
        if line[-1] not in ".!?\"'”":
            continue
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“])", line)
        for part in parts:
            restored = sanitize_untrusted_text(part.replace("∯", ".").strip())
            if len(restored) < 28 or len(restored) > 380:
                continue
            if restored.startswith("=") or restored.endswith(":"):
                continue
            out.append(restored)
    return out


def _parse_wiki_sections(extract: str) -> list[tuple[str, str, list[tuple[str, str]]]]:
    """Parse an `exsectionformat=wiki` extract into `(h2_group, full_heading, [(prev_sent, focal_sent), ...])`."""
    if not extract:
        return []
    heading_re = re.compile(r"^(={2,4})\s*(.+?)\s*\1\s*$", re.MULTILINE)
    sections: list[tuple[str, str, list[tuple[str, str]]]] = []
    last_pos = 0
    current_h2 = "Lead"
    current_full = "Lead"
    skip_until_level: int | None = None

    def _flush_block(raw_block: str, h2_name: str, full_name: str) -> None:
        sents = _split_block_sentences(raw_block)
        if not sents:
            return
        pairs: list[tuple[str, str]] = []
        for idx, focal in enumerate(sents):
            prev = sents[idx - 1] if idx > 0 else ""
            pairs.append((prev, focal))
        sections.append((h2_name, full_name, pairs))

    for match in heading_re.finditer(extract):
        block = extract[last_pos : match.start()]
        if skip_until_level is None:
            _flush_block(block, current_h2, current_full)

        level = len(match.group(1))
        next_title = sanitize_untrusted_text(match.group(2).strip())
        low_title = next_title.lower()

        if skip_until_level is not None:
            if level <= skip_until_level:
                skip_until_level = level if low_title in SKIP_SECTION_TITLES else None
        elif low_title in SKIP_SECTION_TITLES:
            skip_until_level = level

        if level == 2:
            current_h2 = next_title
            current_full = next_title
        else:
            current_full = f"{current_h2} > {next_title}" if current_h2 != "Lead" else next_title
        last_pos = match.end()

    if skip_until_level is None:
        _flush_block(extract[last_pos:], current_h2, current_full)
    return sections


def _format_contextual_snippet(full_heading: str, prev_sent: str, focal_sent: str) -> str:
    """Attach section heading and preceding sentence so scope and antecedents are preserved."""
    if prev_sent:
        trimmed_prev = prev_sent if len(prev_sent) <= 240 else (prev_sent[:237].rsplit(" ", 1)[0] + "...")
        return f"[{full_heading}] {trimmed_prev} {focal_sent}"
    return f"[{full_heading}] {focal_sent}"


def _is_glossary_fragment(focal_sent: str) -> bool:
    """Detect verbless noun-phrase bullet definitions like 'A circular break of stars that create a ring.'"""
    low = focal_sent.lower()
    if re.match(r"^(a|an)\s+(type\s+of|directional\s+break|break\s+of|circular\s+break)\b", low):
        if not re.search(r"\b(is|are|was|were|has|have|can|produces?|creates?\s+a\s+ring\s+when)\b", low.split(",")[0]):
            return True
    return False


def _sentence_richness_key(focal_sent: str, idx_in_group: int) -> tuple[int, int]:
    """Prefer vivid mechanisms, behaviours, origins, and records over bare list lines."""
    has_vivid_cue = bool(
        re.search(
            r"\b(\d+|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion|"
            r"first|earliest|oldest|largest|smallest|fastest|longest|highest|only|memorize|remember|"
            r"camouflage|invented|originated|discovered|unique|unusual)\b",
            focal_sent,
            re.IGNORECASE,
        )
    )
    return (0 if has_vivid_cue else 1, idx_in_group)


def split_into_evidence_sentences(text: str, max_sentences: int = 24) -> list[str]:
    """Extract section-tagged, context-preserving snippets balanced across Level-2 sections."""
    sections = _parse_wiki_sections(text)
    if not sections:
        return []

    selected: list[str] = []
    seen_focals: set[str] = set()

    def _add_formatted(full_heading: str, prev_s: str, focal_s: str) -> bool:
        if focal_s in seen_focals or len(selected) >= max_sentences:
            return False
        seen_focals.add(focal_s)
        selected.append(_format_contextual_snippet(full_heading, prev_s, focal_s))
        return True

    # 1. Keep up to 3 lead sentences for core subject identity
    lead_entries = [sec for sec in sections if sec[0] == "Lead"]
    body_entries = [sec for sec in sections if sec[0] != "Lead"]

    lead_pairs = [pair for _, _, pairs in lead_entries for pair in pairs]
    lead_cap = 3 if body_entries else max_sentences
    for prev_s, focal_s in lead_pairs[:lead_cap]:
        _add_formatted("Lead", prev_s, focal_s)

    # 2. Group body sections by Level-2 heading (`h2_group`) so articles with 30+ Level-3 glossary
    #    or country sub-headings cannot flood the snippet budget, and deprioritize stats/list/admin sections.
    primary_groups: dict[str, list[tuple[str, str, str]]] = {}
    low_prio_groups: dict[str, list[tuple[str, str, str]]] = {}

    for h2_name, full_heading, pairs in body_entries:
        is_low = bool(LOW_PRIORITY_SECTION_RE.search(h2_name) or LOW_PRIORITY_SECTION_RE.search(full_heading))
        target_map = low_prio_groups if is_low else primary_groups
        bucket = target_map.setdefault(h2_name, [])
        # Cap contribution from any single Level-3 sub-heading to at most 2 sentences
        added_from_sub = 0
        for prev_s, focal_s in pairs:
            if _is_glossary_fragment(focal_s):
                continue
            bucket.append((full_heading, prev_s, focal_s))
            added_from_sub += 1
            if full_heading != h2_name and added_from_sub >= 2:
                break

    def _build_ranked_pools(group_map: dict[str, list[tuple[str, str, str]]], per_h2_cap: int) -> list[list[tuple[str, str, str]]]:
        pools: list[list[tuple[str, str, str]]] = []
        for _, items in group_map.items():
            ranked = [
                item
                for _, item in sorted(
                    enumerate(items),
                    key=lambda p: _sentence_richness_key(p[1][2], p[0]),
                )
            ][:per_h2_cap]
            if ranked:
                pools.append(ranked)
        return pools

    # Round-robin across primary Level-2 sections first (capping any single Level-2 section at 5 snippets)
    primary_pools = _build_ranked_pools(primary_groups, per_h2_cap=5)
    round_idx = 0
    while len(selected) < max_sentences and primary_pools:
        progressed = False
        for pool in primary_pools:
            if round_idx < len(pool):
                fh, ps, fs = pool[round_idx]
                _add_formatted(fh, ps, fs)
                progressed = True
                if len(selected) >= max_sentences:
                    break
        if not progressed:
            break
        round_idx += 1

    # 3. Sample at most 2 items total from low-priority list/statistics/admin sections if slots remain
    low_pools = _build_ranked_pools(low_prio_groups, per_h2_cap=1)
    low_added = 0
    for pool in low_pools:
        if len(selected) >= max_sentences or low_added >= 2:
            break
        fh, ps, fs = pool[0]
        if _add_formatted(fh, ps, fs):
            low_added += 1

    # 4. Top up from remaining lead sentences only if article had very few body sections
    for prev_s, focal_s in lead_pairs[lead_cap:]:
        if len(selected) >= max_sentences:
            break
        _add_formatted("Lead", prev_s, focal_s)

    return selected


def fold_accents(text: str) -> str:
    """Strip diacritics via NFKD so accented and unaccented spellings normalize identically.

    Without this, `normalize_alias_key` (which replaces every non `[a-z0-9\\s]` character with a
    space) shreds accented words: "pokemon" written with an acute accent became "pok mon", two
    tokens that match nothing. Both the stored alias and the reader's query pass through here, so
    either spelling resolves to the same key regardless of which one was indexed.

    KNOWN GAP: NFKD only decomposes characters that HAVE a canonical decomposition - a base letter
    plus a combining mark. Letters that are atomic in Unicode survive untouched and are still
    shredded by the punctuation strip, so this fixes some scripts and not others:

        Godel, cafe, Dvorak, Angstrom   fold correctly
        Soren -> "s ren",  Lodz -> "odz",  Strasse -> "stra e"   still broken

    Covering those needs an explicit transliteration map (o-slash -> o, l-stroke -> l, eszett ->
    ss). Not added: every topic in this catalogue is English Wikipedia content, so the gap is
    currently unreachable - but it would bite the moment a Nordic or Polish topic is ingested.
    """
    out: list[str] = []
    for ch in text:
        decomposed = unicodedata.normalize("NFKD", ch)
        base = decomposed[0] if decomposed else ch
        # Fold ONLY when the base character is ASCII Latin. Stripping combining marks
        # indiscriminately corrupts scripts where the mark carries the sound: Japanese dakuten
        # turned the Godzilla katakana into a different word, and the same applies to Cyrillic yo,
        # Greek tonos and decomposed Hangul. Leaving them untouched makes them miss, which is
        # recoverable; silently rewriting them to a different word is not.
        if len(decomposed) > 1 and base.isascii() and base.isalpha():
            out.append("".join(c for c in decomposed if not unicodedata.combining(c)))
        else:
            out.append(ch)
    return "".join(out)


def normalize_query_term(query: str) -> str:
    q = fold_accents(query).strip().lower()
    q = re.sub(r"^(the|a|an)\s+", "", q)
    q = re.sub(r"\s+", " ", q)
    return q


# Irregular English plurals whose singular no suffix rule can derive. Latin/Greek plurals
# ('octopi', 'cacti', 'fungi'), vowel-change plurals ('geese', 'mice') and -en plurals ('oxen').
# Entries are plural -> singular; the singular side is what topic aliases are indexed under.
IRREGULAR_PLURAL_TO_SINGULAR: dict[str, str] = {
    "octopi": "octopus",
    "octopodes": "octopus",
    "cacti": "cactus",
    "fungi": "fungus",
    "nuclei": "nucleus",
    "radii": "radius",
    "stimuli": "stimulus",
    "bacteria": "bacterium",
    "larvae": "larva",
    "antennae": "antenna",
    "vertebrae": "vertebra",
    "algae": "alga",
    "formulae": "formula",
    "oxen": "ox",
    "children": "child",
    "geese": "goose",
    "mice": "mouse",
    "lice": "louse",
    "teeth": "tooth",
    "feet": "foot",
    "men": "man",
    "women": "woman",
    # NOTE: "people" is deliberately absent - src/checks.py treats it as a plurale tantum.
    "knives": "knife",
    "wolves": "wolf",
    "leaves": "leaf",
    "calves": "calf",
    "halves": "half",
    "loaves": "loaf",
    "thieves": "thief",
    "phenomena": "phenomenon",
    "criteria": "criterion",
    "indices": "index",
    "matrices": "matrix",
    "appendices": "appendix",
    "crises": "crisis",
    "analyses": "analysis",
    "theses": "thesis",
    "hypotheses": "hypothesis",
    "oases": "oasis",
    "media": "medium",
    "memoranda": "memorandum",
    "curricula": "curriculum",
    "symposia": "symposium",
}


def singularize_query_term(norm_q: str) -> str:
    """Convert common English plural topic queries ('volcanoes', 'cows', 'berries') to singular.

    Irregular plurals are handled by table lookup first: their singular forms are not reachable by
    suffix rules, and they are too far from the singular for the fuzzy matcher to recover them
    ('octopi' -> 'octopus' is edit distance 2 at 0.714 similarity, below the 0.75 typo gate), so
    without this table a reader typing a correct English plural gets an unknown_topic miss.
    """
    words = norm_q.split()
    if not words:
        return norm_q
    last = words[-1]
    if last in IRREGULAR_PLURAL_TO_SINGULAR:
        return " ".join([*words[:-1], IRREGULAR_PLURAL_TO_SINGULAR[last]])
    if len(last) <= 3:
        return norm_q
    if last.endswith("ies") and len(last) > 4:
        sing = last[:-3] + "y"
    elif last.endswith("oes") and len(last) > 4:
        sing = last[:-2]
    elif last.endswith("uses") and len(last) > 5:
        sing = last[:-2]
    elif last.endswith("ves") and len(last) > 4:
        sing = last[:-3] + "f"
    elif last.endswith(("ches", "shes", "xes", "zes", "sses")):
        sing = last[:-2]
    elif last.endswith("s") and not last.endswith(("ss", "us", "is")):
        sing = last[:-1]
    else:
        sing = last
    return " ".join([*words[:-1], sing])


def classify_entity_kind(
    *,
    claims: dict[str, Any],
    description: str,
    lead_text: str = "",
    is_ambiguous_sense: bool,
    sentence_count: int,
) -> EntityKind:
    """Classify hard topic category using Wikidata claims and strict word-boundary regexes."""
    desc_low = (description or "").lower()
    lead_low = (lead_text or "")[:320].lower()
    combined = f"{desc_low} {lead_low}".strip()

    p31_ids: set[str] = set()
    for stmt in claims.get("P31", []):
        val = (((stmt.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {})
        if isinstance(val, dict) and "id" in val:
            p31_ids.add(val["id"])

    # 1. Living person: P31 contains Q5 (human) and P570 (date of death) is absent
    if HUMAN_QID in p31_ids and "P570" not in claims:
        return "living_person"

    # 2. Place check BEFORE lead-text religious adjectives so cities like "Los Angeles" or
    #    parishes with a church mentioned in sentence 1 are classified accurately as places.
    is_place = "P625" in claims or bool(PLACE_RE.search(desc_low))
    if is_place and not (p31_ids & RELIGIOUS_QIDS) and not (p31_ids & FICTION_QIDS):
        if sentence_count <= 3:
            return "thin"
        return "place"

    # 3. Religious / belief figure (strict word boundaries + description vs lead scoping so
    #    proper nouns like "Los Angeles", "Angel Falls", or "Blue Angels" never match)
    if (p31_ids & RELIGIOUS_QIDS) or RELIGIOUS_DESC_RE.search(desc_low) or RELIGIOUS_LEAD_RE.search(lead_low):
        return "religious_or_belief"

    # 4. Fiction (strict word boundaries: "manga" never matches "Manganese")
    if (p31_ids & FICTION_QIDS) or FICTION_RE.search(combined):
        return "fiction"

    if is_ambiguous_sense:
        return "ambiguous_sense"

    if sentence_count <= 3:
        return "thin"

    if PLACE_RE.search(combined):
        return "place"

    return "general"


def extract_sense_label(title: str, description: str) -> str:
    """Derive a concise sense label such as 'planet' or 'chemical element'."""
    m = re.search(r"\(([^)]+)\)", title)
    if m:
        return m.group(1).strip().lower()
    desc = (description or "").strip()
    if desc:
        short = re.split(r"[,;]| with | in the | of the | from ", desc, maxsplit=1)[0].strip().lower()
        words = short.split()
        return " ".join(words[:4]) if words else "general"
    return "primary"


def _extract_lead_prose_aliases(
    extract: str,
    canonical_title: str,
    entity_kind: EntityKind,
    is_ambiguous: bool,
    sense_label: str | None,
) -> list[str]:
    """Extract genuine synonyms and nicknames from Wikipedia's opening sentences (no typo redirects)."""
    out: set[str] = set()
    extract_head = (extract or "")[:650]

    # 1. Explicit "also known as / also called / also spelled X, Y, and Z"
    for aka_match in re.finditer(
        r"(?:also\s+(?:known|called|spelled|named)(?:\s+as)?)\s+([A-Z][A-Za-z\-]+(?:(?:,\s*|\s+or\s+|\s+and\s+)[A-Z][A-Za-z\-]+){0,5})",
        extract_head,
    ):
        chunk = aka_match.group(1)
        for part in re.split(r",\s*|\s+or\s+|\s+and\s+", chunk):
            clean_p = part.strip().lower()
            if 3 <= len(clean_p) <= 30 and clean_p not in ("the", "and", "or"):
                out.add(clean_p)

    # 2. Explicit noun forms in opening definition ("referred to as cows ... referred to as bulls")
    for ref_match in re.finditer(r"referred\s+to\s+as\s+([a-z][a-z\-]{2,18})", extract_head, re.IGNORECASE):
        term = ref_match.group(1).strip().lower()
        out.add(term)
        out.add(singularize_query_term(term))

    # 3. Living-person surname and quoted nickname ("Lionel Andrés 'Leo' Messi" -> "messi", "leo messi")
    if entity_kind == "living_person":
        base_title = re.sub(r"\s*\([^)]+\)", "", canonical_title).strip()
        title_parts = re.findall(r"[a-z]+", base_title.lower())
        if len(title_parts) >= 2 and len(title_parts[-1]) >= 4:
            surname = title_parts[-1]
            out.add(surname)
            for nick_m in re.finditer(r"[\"“'‘]([A-Z][a-z]{1,14})[\"”'’]", extract_head[:240]):
                nick = nick_m.group(1).strip().lower()
                if nick and nick != surname:
                    out.add(f"{nick} {surname}")

    if is_ambiguous and sense_label and "planet" in sense_label.lower():
        out -= CROSS_MYTH_PLANET_ALIASES
    return sorted(out)


class EvidenceRetriever:
    """Resolves user topics via Wikidata + Wikipedia and extracts multi-section evidence snippets."""

    def __init__(
        self,
        cache: DiskCache,
        http_client: httpx.Client | None = None,
        max_senses: int = 3,
    ) -> None:
        self.cache = cache
        self.max_senses = max_senses
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(20.0, connect=8.0),
            headers={"User-Agent": WIKIMEDIA_USER_AGENT},
            follow_redirects=True,
        )
        self._owns_client = http_client is None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        cache_key = {"url": url, "params": params}
        cached = self.cache.get("wiki", cache_key)
        if cached is not None:
            return cached
        time.sleep(0.35)
        for attempt in range(1, 5):
            resp = self._client.get(url, params=params)
            if resp.status_code in (429, 502, 503, 504) and attempt < 4:
                retry_after = float(resp.headers.get("retry-after") or (1.8 * attempt))
                time.sleep(min(max(retry_after, 1.5 * attempt), 15.0))
                continue
            resp.raise_for_status()
            data = resp.json()
            self.cache.set("wiki", cache_key, data)
            return data
        raise RuntimeError(f"Wikimedia request exhausted retries for {url}")

    def _search_wikidata(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        norm = normalize_query_term(query)
        sing = singularize_query_term(norm)
        merged: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for candidate_q in dict.fromkeys([query.strip(), norm, sing]):
            if not candidate_q:
                continue
            data = self._get_json(
                "https://www.wikidata.org/w/api.php",
                {
                    "action": "wbsearchentities",
                    "search": candidate_q,
                    "language": "en",
                    "format": "json",
                    "limit": limit,
                },
            )
            for hit in data.get("search") or []:
                hid = hit.get("id")
                if hid and hid not in seen_ids:
                    seen_ids.add(hid)
                    merged.append(hit)
        return merged

    def _get_wikidata_entities(self, qids: list[str]) -> dict[str, Any]:
        if not qids:
            return {}
        data = self._get_json(
            "https://www.wikidata.org/w/api.php",
            {
                "action": "wbgetentities",
                "ids": "|".join(qids[:10]),
                "languages": "en",
                "props": "labels|descriptions|aliases|claims|sitelinks",
                "format": "json",
            },
        )
        return data.get("entities") or {}

    def _fetch_wikipedia_article(self, title: str) -> dict[str, Any] | None:
        """Fetch full plain-text Wikipedia article (no exchars 1,200-char clamp) with section markers and redirects."""
        data = self._get_json(
            "https://en.wikipedia.org/w/api.php",
            {
                "action": "query",
                "titles": title,
                "redirects": 1,
                "prop": "extracts|info|pageprops",
                "explaintext": 1,
                "exsectionformat": "wiki",
                "inprop": "url",
                "format": "json",
            },
        )
        pages = (data.get("query") or {}).get("pages") or {}
        for page_id, page in pages.items():
            if str(page_id) == "-1" or "missing" in page:
                return None
            return page
        return None

    def _wikipedia_opensearch_title(self, query: str) -> str | None:
        data = self._get_json(
            "https://en.wikipedia.org/w/api.php",
            {
                "action": "opensearch",
                "search": query.strip(),
                "limit": 3,
                "namespace": 0,
                "format": "json",
            },
        )
        if isinstance(data, list) and len(data) >= 2 and data[1]:
            return str(data[1][0])
        return None

    def resolve_topic(self, raw_query: str) -> list[ResolvedTopicSense]:
        """Resolve a user-typed topic into 1 canonical topic or up to 3 senses if ambiguous."""
        norm_q = normalize_query_term(raw_query)
        sing_q = singularize_query_term(norm_q)
        acceptable_norms = {norm_q, sing_q}
        wd_hits = self._search_wikidata(raw_query, limit=8)
        qids = [h["id"] for h in wd_hits if "id" in h][:10]
        entities = self._get_wikidata_entities(qids)

        candidates: list[dict[str, Any]] = []
        saw_disambig = False

        for hit in wd_hits:
            qid = hit.get("id")
            ent = entities.get(qid) or {}
            claims = ent.get("claims") or {}
            p31_ids = {
                (((s.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {}).get("id")
                for s in claims.get("P31", [])
            }
            if p31_ids & DISAMBIGUATION_QIDS:
                saw_disambig = True
                continue
            sitelinks = ent.get("sitelinks") or {}
            enwiki = (sitelinks.get("enwiki") or {}).get("title")
            if not enwiki:
                continue
            label = ((ent.get("labels") or {}).get("en") or {}).get("value") or hit.get("label") or enwiki
            desc = ((ent.get("descriptions") or {}).get("en") or {}).get("value") or hit.get("description") or ""
            alias_objs = (ent.get("aliases") or {}).get("en") or []
            wd_search_aliases = hit.get("aliases") or []
            aliases = sorted(
                {
                    label.lower(),
                    enwiki.lower(),
                    *(a["value"].lower() for a in alias_objs if isinstance(a, dict) and "value" in a),
                    *(str(a).lower() for a in wd_search_aliases if a),
                }
            )
            sitelink_count = len(sitelinks)
            alias_norms = {normalize_query_term(a) for a in aliases} | {
                singularize_query_term(normalize_query_term(a)) for a in aliases
            }
            base_enwiki = normalize_query_term(re.sub(r"\s*\([^)]+\)", "", enwiki))
            exact_name_match = (
                normalize_query_term(label) in acceptable_norms
                or singularize_query_term(normalize_query_term(label)) in acceptable_norms
                or base_enwiki in acceptable_norms
                or singularize_query_term(base_enwiki) in acceptable_norms
                or bool(acceptable_norms & alias_norms)
            )
            candidates.append(
                {
                    "qid": qid,
                    "enwiki": enwiki,
                    "label": label,
                    "desc": desc,
                    "aliases": aliases,
                    "claims": claims,
                    "sitelink_count": sitelink_count,
                    "exact_name_match": exact_name_match,
                }
            )

        if not candidates:
            fb_title = self._wikipedia_opensearch_title(raw_query)
            if not fb_title:
                return []
            page = self._fetch_wikipedia_article(fb_title)
            if not page or "disambiguation" in (page.get("pageprops") or {}):
                return []
            fb_qid = (page.get("pageprops") or {}).get("wikibase_item")
            fb_cand: dict[str, Any] | None = None
            if fb_qid:
                fb_ent = self._get_wikidata_entities([fb_qid]).get(fb_qid) or {}
                if fb_ent:
                    alias_objs = (fb_ent.get("aliases") or {}).get("en") or []
                    fb_cand = {
                        "qid": fb_qid,
                        "enwiki": str(page.get("title") or fb_title),
                        "label": ((fb_ent.get("labels") or {}).get("en") or {}).get("value") or fb_title,
                        "desc": ((fb_ent.get("descriptions") or {}).get("en") or {}).get("value") or "",
                        "aliases": [a["value"].lower() for a in alias_objs if isinstance(a, dict) and "value" in a],
                        "claims": fb_ent.get("claims") or {},
                    }
            return [self._build_sense_from_page(raw_query=raw_query, page=page, cand=fb_cand, is_ambiguous=False)]

        exact_popular = [
            c for c in candidates if c["exact_name_match"] and c["sitelink_count"] >= 35
        ]
        exact_popular.sort(key=lambda c: c["sitelink_count"], reverse=True)

        seen_titles: set[str] = set()
        unique_exact: list[dict[str, Any]] = []
        for c in exact_popular:
            if c["enwiki"] not in seen_titles:
                seen_titles.add(c["enwiki"])
                unique_exact.append(c)

        is_ambiguous = False
        chosen: list[dict[str, Any]] = []
        if len(unique_exact) >= 2:
            direct_page = self._fetch_wikipedia_article(sing_q.title())
            wiki_is_disambig = bool(direct_page and "disambiguation" in (direct_page.get("pageprops") or {}))
            primary_unparen = "(" not in unique_exact[0]["enwiki"]
            second_is_media_adaptation = bool(
                re.search(r"\((\d{4}\s+)?(film|movie|album|song|tv series|video game|novel)\)", unique_exact[1]["enwiki"].lower())
            )
            if wiki_is_disambig or (saw_disambig and not (primary_unparen and second_is_media_adaptation)):
                is_ambiguous = True
                chosen = unique_exact[: self.max_senses]

        if not chosen:
            exact_any = [c for c in candidates if c["exact_name_match"]]
            pool = exact_any if exact_any else candidates
            pool.sort(key=lambda c: c["sitelink_count"], reverse=True)
            chosen = [pool[0]]

        resolved: list[ResolvedTopicSense] = []
        for cand in chosen:
            page = self._fetch_wikipedia_article(cand["enwiki"])
            if not page or "disambiguation" in (page.get("pageprops") or {}):
                continue
            resolved.append(
                self._build_sense_from_page(
                    raw_query=raw_query,
                    page=page,
                    cand=cand,
                    is_ambiguous=is_ambiguous,
                )
            )
        return resolved

    def _build_sense_from_page(
        self,
        *,
        raw_query: str,
        page: dict[str, Any],
        cand: dict[str, Any] | None,
        is_ambiguous: bool,
    ) -> ResolvedTopicSense:
        title = str(page.get("title") or (cand or {}).get("enwiki") or raw_query)
        url = str(page.get("fullurl") or f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}")
        revid = str(page.get("lastrevid") or "unknown")
        extract = str(page.get("extract") or "")
        sentences = split_into_evidence_sentences(extract, max_sentences=24)

        snippets: list[EvidenceSnippet] = []
        for idx, sent in enumerate(sentences, start=1):
            snippets.append(
                EvidenceSnippet(
                    snippet_id=f"S{idx}",
                    source_url=url,
                    source_title=title,
                    revision_or_qid=f"enwiki_rev:{revid}",
                    quote=sent,
                )
            )

        qid = (cand or {}).get("qid") or (page.get("pageprops") or {}).get("wikibase_item")
        desc = sanitize_untrusted_text((cand or {}).get("desc") or "")
        if qid and desc:
            snippets.append(
                EvidenceSnippet(
                    snippet_id="WD1",
                    source_url=f"https://www.wikidata.org/wiki/{qid}",
                    source_title=f"Wikidata:{qid} ({title})",
                    revision_or_qid=qid,
                    quote=f"{sanitize_untrusted_text(title)}: {desc}.",
                )
            )

        claims = (cand or {}).get("claims") or {}
        kind = classify_entity_kind(
            claims=claims,
            description=desc,
            lead_text=sentences[0] if sentences else "",
            is_ambiguous_sense=is_ambiguous,
            sentence_count=len(sentences),
        )
        sense_label = extract_sense_label(title, desc) if is_ambiguous else None

        alias_set = {
            title.lower(),
            normalize_query_term(raw_query),
            *((cand or {}).get("aliases") or ()),
            *_extract_lead_prose_aliases(extract, title, kind, is_ambiguous, sense_label),
        }
        if is_ambiguous and sense_label and "planet" in sense_label.lower():
            alias_set -= CROSS_MYTH_PLANET_ALIASES

        return ResolvedTopicSense(
            raw_query=raw_query,
            canonical_title=title,
            sense_label=sense_label,
            wikidata_qid=qid,
            wikipedia_url=url,
            wikipedia_revid=revid,
            entity_kind=kind,
            is_ambiguous_sense=is_ambiguous,
            aliases=sorted(a for a in alias_set if a),
            snippets=snippets,
        )
