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
        "explanatory notes",
    }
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


def _parse_wiki_sections(extract: str) -> list[tuple[str, list[str]]]:
    """Parse an `exsectionformat=wiki` plain-text extract into `(section_title, sentences)` blocks."""
    if not extract:
        return []
    heading_re = re.compile(r"^(={2,4})\s*(.+?)\s*\1\s*$", re.MULTILINE)
    sections: list[tuple[str, list[str]]] = []
    last_pos = 0
    current_title = "Lead"
    skip_until_level: int | None = None

    for match in heading_re.finditer(extract):
        block = extract[last_pos : match.start()]
        if skip_until_level is None:
            sents = _split_block_sentences(block)
            if sents:
                sections.append((current_title, sents))

        level = len(match.group(1))
        next_title = match.group(2).strip()
        low_title = next_title.lower()
        if skip_until_level is not None:
            if level <= skip_until_level:
                skip_until_level = level if low_title in SKIP_SECTION_TITLES else None
        elif low_title in SKIP_SECTION_TITLES:
            skip_until_level = level

        current_title = next_title
        last_pos = match.end()

    if skip_until_level is None:
        tail_sents = _split_block_sentences(extract[last_pos:])
        if tail_sents:
            sections.append((current_title, tail_sents))
    return sections


def _sentence_richness_key(sent: str, idx_in_section: int) -> tuple[int, int]:
    """Prefer concrete mechanisms, numbers, comparisons, and records over bare list headers."""
    has_digit_or_num = bool(
        re.search(r"\b(\d+|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion|first|largest|smallest|fastest|longest|highest|only)\b", sent, re.IGNORECASE)
    )
    return (0 if has_digit_or_num else 1, idx_in_section)


def split_into_evidence_sentences(text: str, max_sentences: int = 28) -> list[str]:
    """Extract balanced standalone sentences across lead AND body sections of a full Wikipedia article."""
    sections = _parse_wiki_sections(text)
    if not sections:
        return []

    selected: list[str] = []
    seen: set[str] = set()

    def _add(s: str) -> None:
        if s not in seen and len(selected) < max_sentences:
            seen.add(s)
            selected.append(s)

    # 1. Keep up to 4 lead sentences for core subject identity
    lead_title, lead_sents = sections[0]
    lead_cap = 4 if len(sections) > 1 else max_sentences
    for s in lead_sents[:lead_cap]:
        _add(s)

    # 2. Round-robin across body sections so facts cover anatomy, behaviour, history, and records
    body_pools: list[list[str]] = []
    for _, sents in sections[1:]:
        ranked = [s for _, s in sorted(((i, s) for i, s in enumerate(sents)), key=lambda p: _sentence_richness_key(p[1], p[0]))]
        if ranked:
            body_pools.append(ranked)

    round_idx = 0
    while len(selected) < max_sentences and body_pools:
        progressed = False
        for pool in body_pools:
            if round_idx < len(pool):
                _add(pool[round_idx])
                progressed = True
                if len(selected) >= max_sentences:
                    break
        if not progressed:
            break
        round_idx += 1

    # 3. Top up from remaining lead sentences if body sections were short
    for s in lead_sents[lead_cap:]:
        if len(selected) >= max_sentences:
            break
        _add(s)

    return selected


def normalize_query_term(query: str) -> str:
    q = query.strip().lower()
    q = re.sub(r"^(the|a|an)\s+", "", q)
    q = re.sub(r"\s+", " ", q)
    return q


def singularize_query_term(norm_q: str) -> str:
    """Convert common English plural topic queries ('volcanoes', 'cows', 'berries') to singular."""
    words = norm_q.split()
    if not words:
        return norm_q
    last = words[-1]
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
        sentences = split_into_evidence_sentences(extract, max_sentences=28)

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
