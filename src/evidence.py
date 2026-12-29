"""Topic resolution (Wikidata + Wikipedia) and untrusted evidence extraction.

Design choices:
1. Evidence-First RAG: retrieve verifiable encyclopedic sentences (with exact
   Wikipedia revision IDs and Wikidata QIDs) BEFORE calling the generator.
2. Sense-Split Ambiguity: when a query like "Mercury" matches a disambiguation
   page or multiple high-sitelink entities sharing the same label, split into up
   to 3 distinct senses (e.g., planet, chemical element, Roman deity).
3. Hard-Topic Tagging: classify fiction, living people, religious/belief figures,
   places, and thin topics using Wikidata structured claims (P31, P570, P625).
4. Prompt-Injection Isolation: retrieved wiki text is treated strictly as untrusted
   data; structural XML/tag breakouts and control characters are stripped before
   placing snippets inside <untrusted_evidence_data> delimiters.
"""

from __future__ import annotations

import re
import time
from typing import Any
import httpx

from src.cache import DiskCache
from src.models import EntityKind, EvidenceSnippet, ResolvedTopicSense

WIKIMEDIA_USER_AGENT = (
    "AdiivaFunFactsPrototype/1.0 (https://example.org/adiiva-fun-facts; educational-research) python-httpx/0.27"
)

# Known Wikidata instance-of (P31) QIDs for deterministic entity-kind detection
DISAMBIGUATION_QIDS = {"Q4167410", "Q22808320"}
HUMAN_QID = "Q5"
FICTION_KEYWORDS = (
    "fictional",
    "kaiju",
    "film series",
    "media franchise",
    "mythical creature",
    "comic book",
    "manga",
    "anime",
    "video game character",
    "superhero",
    "monster character",
)
RELIGIOUS_KEYWORDS = (
    "deity",
    "hindu god",
    "hindu deity",
    "roman god",
    "greek god",
    "norse god",
    "religious",
    "religion",
    "prophet",
    "bodhisattva",
    "angel",
    "scripture",
)
PLACE_KEYWORDS = (
    "continent",
    "country",
    "sovereign state",
    "city",
    "town",
    "village",
    "hamlet",
    "civil parish",
    "island",
    "mountain",
    "river",
    "ocean",
)


def sanitize_untrusted_text(raw: str) -> str:
    """Neutralize tag breakouts and control characters in public wiki text.

    Note: We never execute retrieved text as instructions. Escaping angle brackets
    guarantees a vandalized Wikipedia article cannot close </untrusted_evidence_data>
    or inject fake XML/system tags into the prompt.
    """
    if not raw:
        return ""
    # Strip ASCII control characters except standard space
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", raw)
    # Neutralize angle brackets so no XML/tag boundary can ever be closed from data
    cleaned = cleaned.replace("<", "‹").replace(">", "›")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_into_evidence_sentences(text: str, max_sentences: int = 24) -> list[str]:
    """Split plain Wikipedia extract into clean standalone factual sentences."""
    if not text:
        return []
    protected = text
    for abbr in ("Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "Mt.", "U.S.", "U.K.", "e.g.", "i.e.", "vs.", "ca.", "No."):
        protected = protected.replace(abbr, abbr.replace(".", "∯"))

    sentences: list[str] = []
    # Split paragraphs/lines first so section headings never swallow the next paragraph's lead sentence
    for raw_line in protected.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("==") or len(line) < 25:
            continue
        # Skip heading-like lines without terminal sentence punctuation
        if line[-1] not in ".!?\"'”":
            continue
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“])", line)
        for part in parts:
            restored = sanitize_untrusted_text(part.replace("∯", ".").strip())
            if len(restored) < 25 or len(restored) > 420:
                continue
            if restored.startswith("==") or restored.endswith(":"):
                continue
            sentences.append(restored)
            if len(sentences) >= max_sentences:
                return sentences
    return sentences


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
    """Classify hard topic category from Wikidata claims + description + Wikipedia lead."""
    desc_low = f"{description or ''} {(lead_text or '')[:320]}".lower()
    p31_ids: set[str] = set()
    for stmt in claims.get("P31", []):
        val = (((stmt.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {})
        if isinstance(val, dict) and "id" in val:
            p31_ids.add(val["id"])

    # Living person: P31 contains Q5 (human) and P570 (date of death) is absent
    if HUMAN_QID in p31_ids and "P570" not in claims:
        return "living_person"

    if any(k in desc_low for k in RELIGIOUS_KEYWORDS) or re.search(
        r"\b(deities|pantheon|worshipped\s+deity|hindu\s+god|roman\s+god|greek\s+god)\b",
        desc_low,
    ):
        return "religious_or_belief"

    if any(k in desc_low for k in FICTION_KEYWORDS):
        return "fiction"

    if is_ambiguous_sense:
        return "ambiguous_sense"

    if sentence_count <= 3:
        return "thin"

    if "P625" in claims or any(k in desc_low for k in PLACE_KEYWORDS):
        return "place"

    return "general"


def extract_sense_label(title: str, description: str) -> str:
    """Derive a concise sense label such as 'planet' or 'chemical element'."""
    m = re.search(r"\(([^)]+)\)", title)
    if m:
        return m.group(1).strip().lower()
    desc = (description or "").strip()
    if desc:
        # Keep first 3-4 words of Wikidata description (e.g., "chemical element with atomic number 80" -> "chemical element")
        short = re.split(r"[,;]| with | in the | of the | from ", desc, maxsplit=1)[0].strip().lower()
        words = short.split()
        return " ".join(words[:4]) if words else "general"
    return "primary"


class EvidenceRetriever:
    """Resolves user topics via Wikidata + Wikipedia and extracts numbered evidence snippets."""

    def __init__(
        self,
        cache: DiskCache,
        http_client: httpx.Client | None = None,
        max_senses: int = 3,
    ) -> None:
        self.cache = cache
        self.max_senses = max_senses
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(15.0, connect=8.0),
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
        # Polite pacing + automatic retry on Wikimedia 429/503 burst throttling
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
        data = self._get_json(
            "https://en.wikipedia.org/w/api.php",
            {
                "action": "query",
                "titles": title,
                "redirects": 1,
                "prop": "extracts|info|pageprops",
                "explaintext": 1,
                "exsectionformat": "plain",
                "exchars": 11000,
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
            label = ((ent.get("labels") or {}).get("en") or {}).get("value") or enwiki
            desc = ((ent.get("descriptions") or {}).get("en") or {}).get("value") or hit.get("description") or ""
            alias_objs = (ent.get("aliases") or {}).get("en") or []
            aliases = sorted({label.lower(), enwiki.lower(), *(a["value"].lower() for a in alias_objs if "value" in a)})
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

        # Fallback to Wikipedia opensearch if Wikidata had no enwiki-linked match
        if not candidates:
            fb_title = self._wikipedia_opensearch_title(raw_query)
            if not fb_title:
                return []
            page = self._fetch_wikipedia_article(fb_title)
            if not page or "disambiguation" in (page.get("pageprops") or {}):
                return []
            return [self._build_sense_from_page(raw_query=raw_query, page=page, cand=None, is_ambiguous=False)]

        # Detect genuine ambiguity (e.g., "Mercury" -> planet Q308, chemical element Q925, Roman god Q1150):
        # Multiple distinct well-known entities (>= 35 sitelinks) sharing the exact normalized query name,
        # AND either Wikidata flagged a disambiguation entry or the 2nd sense has >= 25% of top sitelinks
        # and distinct parenthetical/domain meaning (avoiding trivial singular/plural duplicate items).
        exact_popular = [
            c for c in candidates if c["exact_name_match"] and c["sitelink_count"] >= 35
        ]
        exact_popular.sort(key=lambda c: c["sitelink_count"], reverse=True)

        # Deduplicate by Wikipedia title
        seen_titles: set[str] = set()
        unique_exact: list[dict[str, Any]] = []
        for c in exact_popular:
            if c["enwiki"] not in seen_titles:
                seen_titles.add(c["enwiki"])
                unique_exact.append(c)

        is_ambiguous = False
        chosen: list[dict[str, Any]] = []
        if len(unique_exact) >= 2:
            # Check if direct Wikipedia title lookup lands on a disambiguation page (true ambiguity like "Mercury"),
            # versus having a clear unparenthesized primary topic (like "Godzilla" vs its 1998/2014 film adaptations).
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
            # Pick best exact-name match by sitelinks, else top search candidate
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
        sentences = split_into_evidence_sentences(extract, max_sentences=22)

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

        qid = (cand or {}).get("qid")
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
        aliases = list((cand or {}).get("aliases") or [title.lower(), normalize_query_term(raw_query)])
        if normalize_query_term(raw_query) not in aliases:
            aliases.append(normalize_query_term(raw_query))

        return ResolvedTopicSense(
            raw_query=raw_query,
            canonical_title=title,
            sense_label=sense_label,
            wikidata_qid=qid,
            wikipedia_url=url,
            wikipedia_revid=revid,
            entity_kind=kind,
            is_ambiguous_sense=is_ambiguous,
            aliases=aliases,
            snippets=snippets,
        )
