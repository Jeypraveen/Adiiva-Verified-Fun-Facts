"""Part 2 Catalogue Service: Ingestion Dedupe, Fast Fetch (<50ms p99), Recall & Audit.

Core guarantees (docs/requirements.md Section 4):
1. Fast non-blocking Fetch: L1 in-memory topic/alias/fact cache serves matching
   facts in <1 ms locally (~15 ms with durable remote Turso `reader_seen` write),
   NEVER calls an LLM or external wiki API, and answers unknown topics immediately.
2. Best-First & No Repeats: ranks by `fun_score DESC, fact_id ASC` and writes
   returned `fact_id`s to `reader_seen` synchronously before returning so a reader
   never receives the same fact twice, even across server restarts.
3. Age & Safety Filtering: `fact.min_age <= target_max_age` (`6-8` -> 8, `9-12` -> 12,
   `6-12` -> 12, or exact `age`) and `strictness` (`strict` vs `standard`).
4. Near-Duplicate Refusal: `ingest_candidate()` blocks exact normalized hash repeats
   and semantic/lexical paraphrases of stored facts, auditing every refusal.
5. Fast Recall Tombstone: `recall_fact()` flips `status='recalled'`, records why in
   `fact_recalls`, and synchronously evicts the fact from L1 cache (plus 60s L1 TTL
   bound for multi-worker deployments).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Iterable, Literal
import uuid

from pydantic import BaseModel, Field

from src.checks import (
    DedupeChecker,
    check_clear_on_its_own_rules,
    check_fits_age_rules,
    check_fun_rules,
    check_neutral_rules,
    check_safe_rules,
    check_true_citation_rules,
    fact_norm_hash,
)
from src.config import Settings
from src.db import DatabaseBackend, LocalSQLiteBackend, TursoHTTPBackend
from src.evidence import CROSS_MYTH_PLANET_ALIASES
from src.matcher import TopicMatcher, normalize_alias_key
from src.models import EvidenceSnippet, FactCandidateRecord, SevenChecks, TopicRunResult

# Max fact_ids per scoped `reader_seen` lookup. Keeps the bound parameter count far below
# SQLite's default SQLITE_MAX_VARIABLE_NUMBER (999) even for very fact-rich topics.
_SEEN_LOOKUP_CHUNK = 400

AgeBand = Literal["6-8", "9-12", "6-12"]
Strictness = Literal["strict", "standard"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_topic_id(canonical_title: str, sense_label: str | None = None) -> str:
    base = re.sub(r"\s*\([^)]+\)", "", canonical_title.lower()).strip()
    slug = re.sub(r"[^a-z0-9]+", "_", base).strip("_") or "topic"
    if sense_label:
        s_slug = re.sub(r"[^a-z0-9]+", "_", sense_label.lower()).strip("_")
        if s_slug:
            return f"{slug}__{s_slug}"
    return slug


def resolve_max_age(age: int | None, age_band: AgeBand = "6-12") -> int:
    if age is not None:
        return min(12, max(6, int(age)))
    if age_band == "6-8":
        return 8
    return 12


class ServedFact(BaseModel):
    """Compact fact payload returned to a reader on GET /fetch."""

    fact_id: str
    topic_id: str
    topic_title: str
    sense_label: str | None = None
    fact_text: str
    min_age: int
    safety_level: str
    fun_score: int


class FetchResponse(BaseModel):
    """Structured response for GET /fetch."""

    query: str
    reader_id: str
    hit: bool
    miss_reason: str | None = None
    match_strategy: str
    matched_topic_ids: list[str] = Field(default_factory=list)
    ambiguous: bool = False
    available_senses: list[str] = Field(default_factory=list)
    queued_for_generation: bool = False
    facts: list[ServedFact] = Field(default_factory=list)
    server_latency_ms: float


@dataclass
class _L1Snapshot:
    built_at: float
    matcher: TopicMatcher
    topics_by_id: dict[str, dict[str, Any]]
    total_active_facts: int


def create_database_backend(settings: Settings) -> tuple[DatabaseBackend, str]:
    """Select Turso Cloud SQLite when configured, otherwise local SQLite WAL."""
    t_url = settings.turso_database_url
    t_tok = settings.turso_auth_token
    if t_url and t_tok and "paste_" not in t_tok.lower():
        backend = TursoHTTPBackend(database_url=t_url, auth_token=t_tok)
        backend.init_schema()
        return backend, "turso"
    local = LocalSQLiteBackend(settings.sqlite_db_path)
    local.init_schema()
    return local, "sqlite"


class CatalogueService:
    """Thread-safe catalogue managing topics, aliases, facts, recalls, audits, and fetches."""

    def __init__(
        self,
        backend: DatabaseBackend,
        *,
        backend_kind: str = "sqlite",
        cache_ttl_seconds: float = 60.0,
        use_embeddings_for_ingest_dedupe: bool = True,
    ) -> None:
        self.db = backend
        self.backend_kind = backend_kind
        self.cache_ttl_seconds = cache_ttl_seconds
        self.use_embeddings_for_ingest_dedupe = use_embeddings_for_ingest_dedupe
        self._cache_lock = threading.RLock()
        self._l1: _L1Snapshot | None = None
        # Bounded per-topic LRU fact cache (never loads the entire facts table into RAM)
        self._topic_facts_lru: OrderedDict[str, tuple[float, list[dict[str, Any]]]] = OrderedDict()
        self._max_cached_topics = 2048

    def warm_cache(self) -> None:
        snap = self._get_l1()
        # Pre-warm small catalogues (<= 64 topics) so seeded topics serve with 0 cold DB hits
        if len(snap.topics_by_id) <= 64:
            for tid in list(snap.topics_by_id.keys()):
                self.get_active_facts_for_topic(tid)

    def invalidate_cache(self, topic_id: str | None = None) -> None:
        with self._cache_lock:
            if topic_id is not None:
                self._topic_facts_lru.pop(topic_id, None)
                if self._l1 is not None:
                    cnt_rows = self.db.query_all("SELECT COUNT(*) AS cnt FROM facts WHERE status = 'active'")
                    self._l1.total_active_facts = int(cnt_rows[0]["cnt"]) if cnt_rows else 0
            else:
                self._l1 = None
                self._topic_facts_lru.clear()

    def get_active_facts_for_topic(self, topic_id: str) -> list[dict[str, Any]]:
        """Fetch active facts for ONE topic via per-topic LRU + TTL cache (O(1) per topic at 50M scale)."""
        now = time.monotonic()
        with self._cache_lock:
            entry = self._topic_facts_lru.get(topic_id)
            if entry is not None and (now - entry[0]) < self.cache_ttl_seconds:
                self._topic_facts_lru.move_to_end(topic_id)
                return entry[1]

        rows = self.db.query_all(
            """
            SELECT fact_id, topic_id, fact_text, min_age, safety_level, fun_score
            FROM facts
            WHERE topic_id = ? AND status = 'active'
            ORDER BY fun_score DESC, fact_id ASC
            """,
            [topic_id],
        )
        with self._cache_lock:
            self._topic_facts_lru[topic_id] = (time.monotonic(), rows)
            self._topic_facts_lru.move_to_end(topic_id)
            while len(self._topic_facts_lru) > self._max_cached_topics:
                self._topic_facts_lru.popitem(last=False)
        return rows

    def get_cached_topic_run(self, topic_query: str) -> TopicRunResult | None:
        """Return an immediate 0-LLM TopicRunResult if active facts already exist in the durable catalogue.

        Design guarantees:
        - Reads active facts plus stored rejected audit records and real production cost from DB.
        - Returns None when 0 active facts exist (so a 0-kept topic or a fully-recalled topic is
          never permanently frozen as cached).
        - Respects recalls across multi-worker deployments without unbounded per-worker memory caches.
        """
        norm = normalize_alias_key(topic_query)
        if not norm:
            return None

        snap = self._get_l1()
        m_res = snap.matcher.match(topic_query)
        if not m_res.matched_topic_ids or m_res.match_strategy not in ("exact_alias", "stemmed_alias"):
            return None

        placeholders = ", ".join("?" for _ in m_res.matched_topic_ids)
        rows = self.db.query_all(
            f"""
            SELECT f.*, t.canonical_title, t.sense_label, t.entity_kind, t.wikidata_qid
            FROM facts f
            JOIN topics t ON t.topic_id = f.topic_id
            WHERE f.topic_id IN ({placeholders}) AND f.status = 'active'
            ORDER BY f.fun_score DESC, f.fact_id ASC
            LIMIT 10
            """,
            list(m_res.matched_topic_ids),
        )
        if not rows:
            return None

        resolved_senses: list[str] = []
        canonical_titles: list[str] = []
        meta_by_title: dict[str, dict[str, Any]] = {}
        for tid in m_res.matched_topic_ids:
            t_meta = snap.topics_by_id.get(tid)
            if t_meta:
                title = t_meta["canonical_title"]
                s_lbl = t_meta["sense_label"]
                has_paren = bool(s_lbl and f"({s_lbl.lower()})" in title.lower())
                resolved_senses.append(title if (not s_lbl or has_paren) else f"{title} ({s_lbl})")
                canonical_titles.append(title)
                meta_by_title[title] = t_meta

        kept_records: list[FactCandidateRecord] = []
        run_ids: list[str] = []
        for rank_idx, row in enumerate(rows, start=1):
            if row["run_id"] not in run_ids:
                run_ids.append(row["run_id"])
            ev_list = [EvidenceSnippet.model_validate(e) for e in json.loads(row["evidence_json"])]
            checks_obj = SevenChecks.model_validate_json(row["checks_json"])
            kept_records.append(
                FactCandidateRecord(
                    run_id=row["run_id"],
                    topic_query=topic_query,
                    resolved_topic=row["canonical_title"],
                    sense_label=row["sense_label"],
                    entity_kind=row["entity_kind"],
                    wikidata_qid=row["wikidata_qid"],
                    fact_text=row["fact_text"],
                    decision="kept",
                    rank=rank_idx,
                    checks=checks_obj,
                    rejection_reasons=[],
                    min_age=int(row["min_age"]),
                    safety_level=row["safety_level"],
                    fun_score=int(row["fun_score"]),
                    evidence=ev_list,
                    direct_cost_usd=float(row["direct_cost_usd"]),
                    allocated_cost_per_kept_usd=row["allocated_cost_per_kept_usd"],
                    generator_model=row["generator_model"],
                    verifier_model=row["verifier_model"],
                )
            )

        rejected_records: list[FactCandidateRecord] = []
        if canonical_titles:
            t_ph = ", ".join("?" for _ in canonical_titles)
            rej_rows = self.db.query_all(
                f"""
                SELECT run_id, topic_query, resolved_topic, fact_text, checks_json,
                       rejection_reasons_json, evidence_json, cost_usd
                FROM candidate_audit
                WHERE decision = 'rejected' AND resolved_topic IN ({t_ph})
                ORDER BY created_at DESC
                LIMIT 40
                """,
                canonical_titles,
            )
            seen_rej_texts: set[str] = set()
            for rr in rej_rows:
                if rr["fact_text"] in seen_rej_texts:
                    continue
                seen_rej_texts.add(rr["fact_text"])
                t_meta = meta_by_title.get(rr["resolved_topic"], {})
                ev_list = [EvidenceSnippet.model_validate(e) for e in json.loads(rr["evidence_json"])]
                checks_obj = SevenChecks.model_validate_json(rr["checks_json"])
                reasons_list = json.loads(rr["rejection_reasons_json"]) or checks_obj.failure_reasons()
                rejected_records.append(
                    FactCandidateRecord(
                        run_id=rr["run_id"],
                        topic_query=topic_query,
                        resolved_topic=rr["resolved_topic"],
                        sense_label=t_meta.get("sense_label"),
                        entity_kind=t_meta.get("entity_kind") or "general",
                        wikidata_qid=t_meta.get("wikidata_qid"),
                        fact_text=rr["fact_text"],
                        decision="rejected",
                        rank=None,
                        checks=checks_obj,
                        rejection_reasons=reasons_list,
                        evidence=ev_list,
                        direct_cost_usd=float(rr["cost_usd"] or 0.0),
                        allocated_cost_per_kept_usd=None,
                        generator_model=kept_records[0].generator_model,
                        verifier_model=kept_records[0].verifier_model,
                    )
                )

        # Compute stored production cost from kept allocated costs (or direct costs fallback)
        alloc_vals = [
            float(k.allocated_cost_per_kept_usd)
            for k in kept_records
            if k.allocated_cost_per_kept_usd is not None and float(k.allocated_cost_per_kept_usd) > 0
        ]
        if alloc_vals:
            total_cost = round(sum(alloc_vals), 6)
        else:
            total_cost = round(
                sum(k.direct_cost_usd for k in kept_records) + sum(r.direct_cost_usd for r in rejected_records),
                6,
            )
        per_1k = round((total_cost / len(kept_records)) * 1000.0, 4) if kept_records and total_cost > 0 else None

        return TopicRunResult(
            run_id=run_ids[0] if run_ids else "run_cached",
            topic_query=topic_query,
            is_ambiguous=m_res.ambiguous,
            resolved_senses=resolved_senses,
            kept_facts=kept_records,
            rejected_candidates=rejected_records,
            call_ledger=[],
            total_cost_usd=total_cost,
            cost_per_1000_kept_usd=per_1k,
            cached_result=True,
        )

    def _get_l1(self) -> _L1Snapshot:
        with self._cache_lock:
            now = time.monotonic()
            if self._l1 is not None and (now - self._l1.built_at) < self.cache_ttl_seconds:
                return self._l1
            snap = self._build_l1_snapshot()
            self._l1 = snap
            return snap

    def _build_l1_snapshot(self) -> _L1Snapshot:
        topic_rows, alias_rows, count_rows = self.db.query_batch(
            [
                ("SELECT topic_id, canonical_title, sense_label, entity_kind, wikidata_qid FROM topics", ()),
                ("SELECT alias_norm, topic_id FROM topic_aliases", ()),
                ("SELECT COUNT(*) AS cnt FROM facts WHERE status = 'active'", ()),
            ]
        )

        topics_by_id = {r["topic_id"]: r for r in topic_rows}
        sense_labels = {r["topic_id"]: r["sense_label"] for r in topic_rows}
        alias_map: dict[str, list[str]] = {}
        for ar in alias_rows:
            alias_map.setdefault(ar["alias_norm"], []).append(ar["topic_id"])

        matcher = TopicMatcher(alias_to_topic_ids=alias_map, topic_sense_labels=sense_labels)
        total_active = int(count_rows[0]["cnt"]) if count_rows else 0
        return _L1Snapshot(
            built_at=time.monotonic(),
            matcher=matcher,
            topics_by_id=topics_by_id,
            total_active_facts=total_active,
        )

    def stats(self) -> dict[str, Any]:
        snap = self._get_l1()
        q_rows = self.db.query_all("SELECT COUNT(*) AS cnt FROM topic_miss_queue WHERE status = 'queued'")
        return {
            "backend": self.backend_kind,
            "topics": len(snap.topics_by_id),
            "active_facts": snap.total_active_facts,
            "queued_misses": int(q_rows[0]["cnt"]) if q_rows else 0,
        }

    def register_topic_and_aliases(
        self,
        *,
        canonical_title: str,
        sense_label: str | None,
        entity_kind: str,
        wikidata_qid: str | None,
        raw_query: str | None = None,
        extra_aliases: Iterable[str] = (),
    ) -> str:
        topic_id = make_topic_id(canonical_title, sense_label)
        now = utc_now_iso()
        stmts: list[tuple[str, list[Any]]] = [
            (
                """
                INSERT INTO topics (topic_id, canonical_title, sense_label, entity_kind, wikidata_qid, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(topic_id) DO UPDATE SET
                    wikidata_qid = COALESCE(excluded.wikidata_qid, topics.wikidata_qid)
                """,
                [topic_id, canonical_title, sense_label, entity_kind, wikidata_qid, now],
            )
        ]

        base_title = re.sub(r"\s*\([^)]+\)", "", canonical_title).strip()
        alias_pairs: list[tuple[str, str]] = [
            (canonical_title, "canonical"),
            (base_title, "canonical_base"),
        ]
        if raw_query:
            alias_pairs.append((raw_query, "raw_query"))
        if entity_kind == "living_person":
            parts = re.findall(r"[a-z]+", base_title.lower())
            if len(parts) >= 2 and len(parts[-1]) >= 4:
                alias_pairs.append((parts[-1], "person_surname"))
        for ext in extra_aliases:
            if ext:
                alias_pairs.append((ext, "wikidata_alias"))

        is_planet_sense = bool(sense_label and "planet" in sense_label.lower())
        seen_norms: set[str] = set()
        for raw_a, src in alias_pairs:
            norm_a = normalize_alias_key(raw_a)
            if not norm_a or len(norm_a) > 60 or norm_a in seen_norms:
                continue
            if is_planet_sense and norm_a in CROSS_MYTH_PLANET_ALIASES:
                continue
            seen_norms.add(norm_a)
            stmts.append(
                (
                    """
                    INSERT OR IGNORE INTO topic_aliases (alias_norm, topic_id, alias_source)
                    VALUES (?, ?, ?)
                    """,
                    [norm_a, topic_id, src],
                )
            )

        existing_topic = self._l1 is not None and topic_id in self._l1.topics_by_id and not extra_aliases
        self.db.execute_batch(stmts)
        if existing_topic and self._l1 is not None:
            norm_rq = normalize_alias_key(raw_query) if raw_query else ""
            if not norm_rq or norm_rq in self._l1.matcher.exact_map:
                return topic_id
        self.invalidate_cache()
        return topic_id

    def _find_recalled_evidence_conflict(
        self,
        topic_id: str,
        evidence: Iterable[EvidenceSnippet],
        *,
        match_quotes: bool = True,
    ) -> tuple[str, str] | None:
        """Return `(recalled_fact_id, matched_evidence_ref)` if any cited snippet/quote belongs to a recalled fact."""
        ev_list = list(evidence)
        if not ev_list:
            return None
        recalled_rows = self.db.query_all(
            "SELECT fact_id, topic_id, evidence_json FROM facts WHERE status = 'recalled'"
        )
        if not recalled_rows:
            return None

        for c_ev in ev_list:
            c_sid = (c_ev.snippet_id or "").strip()
            c_url = (c_ev.source_url or "").strip().lower()
            c_qhash = fact_norm_hash(c_ev.quote) if (match_quotes and c_ev.quote and c_ev.quote.strip()) else ""
            for r_row in recalled_rows:
                raw_ev = r_row.get("evidence_json")
                if not isinstance(raw_ev, str) or not raw_ev.strip():
                    continue
                try:
                    parsed = json.loads(raw_ev)
                except json.JSONDecodeError:
                    continue
                for r_ev in parsed:
                    if not isinstance(r_ev, dict):
                        continue
                    r_sid = str(r_ev.get("snippet_id") or "").strip()
                    r_url = str(r_ev.get("source_url") or "").strip().lower()
                    r_quote = str(r_ev.get("quote") or "").strip()
                    r_qhash = fact_norm_hash(r_quote) if (match_quotes and r_quote) else ""
                    if c_url and r_url and c_url == r_url and c_sid and r_sid and c_sid == r_sid:
                        return str(r_row["fact_id"]), f"{c_sid} ({c_ev.source_url})"
                    if str(r_row["topic_id"]) == topic_id and c_sid and r_sid and c_sid == r_sid:
                        return str(r_row["fact_id"]), f"{c_sid} on {topic_id}"
                    if c_qhash and r_qhash and c_qhash == r_qhash:
                        return str(r_row["fact_id"]), f"quote match ({c_sid or 'quote'})"
        return None

    def _hold_candidate_for_recalled_evidence(
        self,
        record: FactCandidateRecord,
        *,
        topic_id: str,
        recalled_fact_id: str,
        ev_ref: str,
        now: str,
    ) -> tuple[bool, str, str]:
        """Store candidate in `facts` with `status='held'` (never served) and record `held_recalled_evidence` audit."""
        n_hash = fact_norm_hash(record.fact_text or "[empty]")
        fact_id = f"fact_{n_hash[:16]}"
        reason = f"Held: cites the same evidence ({ev_ref}) as recalled fact {recalled_fact_id}."
        ev_json = json.dumps([e.model_dump() for e in record.evidence], ensure_ascii=False)
        chk_json = record.checks.model_dump_json()
        self.db.execute_batch(
            [
                (
                    """
                    INSERT OR IGNORE INTO facts (
                        fact_id, topic_id, fact_text, norm_hash, min_age, safety_level, fun_score,
                        status, evidence_json, checks_json, direct_cost_usd,
                        allocated_cost_per_kept_usd, generator_model, verifier_model, run_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'held', ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        fact_id,
                        topic_id,
                        record.fact_text,
                        n_hash,
                        record.min_age,
                        record.safety_level,
                        record.fun_score,
                        ev_json,
                        chk_json,
                        record.direct_cost_usd,
                        record.allocated_cost_per_kept_usd,
                        record.generator_model,
                        record.verifier_model,
                        record.run_id,
                        now,
                    ],
                ),
                (
                    """
                    INSERT INTO candidate_audit (
                        audit_id, run_id, topic_query, resolved_topic, fact_text, decision,
                        checks_json, rejection_reasons_json, evidence_json, cost_usd, created_at
                    ) VALUES (?, ?, ?, ?, ?, 'held_recalled_evidence', ?, ?, ?, ?, ?)
                    """,
                    [
                        f"aud_{uuid.uuid4().hex[:14]}",
                        record.run_id,
                        record.topic_query,
                        record.resolved_topic,
                        record.fact_text,
                        chk_json,
                        json.dumps([reason], ensure_ascii=False),
                        ev_json,
                        record.direct_cost_usd,
                        now,
                    ],
                ),
            ]
        )
        return False, reason, fact_id

    def hold_if_cites_recalled_evidence_precheck(
        self,
        record: FactCandidateRecord,
    ) -> tuple[bool, str | None, str | None]:
        """Fast pre-verification check holding candidates whose cited `(topic_id/source_url, snippet_id)` is recalled."""
        topic_id = make_topic_id(record.resolved_topic, record.sense_label)
        # Match only by authoritative snippet_id + topic_id/source_url before server quote retrieval
        conflict = self._find_recalled_evidence_conflict(topic_id, record.evidence, match_quotes=False)
        if conflict is None:
            return False, None, None
        now = utc_now_iso()
        self.register_topic_and_aliases(
            canonical_title=record.resolved_topic,
            sense_label=record.sense_label,
            entity_kind=record.entity_kind,
            wikidata_qid=record.wikidata_qid,
            raw_query=record.topic_query,
        )
        _, reason, fact_id = self._hold_candidate_for_recalled_evidence(
            record,
            topic_id=topic_id,
            recalled_fact_id=conflict[0],
            ev_ref=conflict[1],
            now=now,
        )
        return True, reason, fact_id

    def record_failed_ingest_audit(self, record: FactCandidateRecord, *, reason: str) -> None:
        """Audit an external ingest call that failed closed during server evidence/LLM verification."""
        # Strip untrusted caller quotes before writing the failed-closed audit row
        stripped_ev = [e.model_copy(update={"quote": "[ignored caller quote]"}) for e in record.evidence]
        sanitized_rec = record.model_copy(update={"evidence": stripped_ev, "direct_cost_usd": 0.0})
        self._insert_audit(sanitized_rec, decision="rejected", reasons=[reason], created_at=utc_now_iso())

    def ingest_candidate(
        self,
        record: FactCandidateRecord,
        *,
        extra_aliases: Iterable[str] = (),
    ) -> tuple[bool, str | None, str | None]:
        """Store candidate in audit trail; if kept & non-duplicate, insert active fact.

        Returns `(accepted_into_facts, refusal_or_rejection_reason, fact_id)`.
        """
        now = utc_now_iso()
        topic_id = self.register_topic_and_aliases(
            canonical_title=record.resolved_topic,
            sense_label=record.sense_label,
            entity_kind=record.entity_kind,
            wikidata_qid=record.wikidata_qid,
            raw_query=record.topic_query,
            extra_aliases=extra_aliases,
        )

        # Rejected candidates from Part 1 are recorded in candidate_audit only
        if record.decision != "kept" or not record.checks.all_passed:
            reasons = record.rejection_reasons or record.checks.failure_reasons()
            self._insert_audit(record, decision="rejected", reasons=reasons, created_at=now)
            return False, "; ".join(reasons) or "Failed verification checks.", None

        # Never trust caller-supplied check booleans blindly: enforce deterministic hard-veto checks
        # AND citation grounding at the catalogue ingest boundary.
        subj_terms = [record.resolved_topic, record.topic_query, *extra_aliases]
        snip_map = {e.snippet_id: e for e in record.evidence if e.snippet_id}
        cited_ids = [e.snippet_id for e in record.evidence if e.snippet_id]
        boundary_failures: list[str] = []
        for chk_name, verdict in (
            (
                "true",
                check_true_citation_rules(
                    fact_text=record.fact_text,
                    cited_ids=cited_ids,
                    snippet_map=snip_map,
                ),
            ),
            (
                "clear_on_its_own",
                check_clear_on_its_own_rules(
                    fact_text=record.fact_text,
                    subject_terms=subj_terms,
                    is_ambiguous_sense=bool(record.sense_label),
                    sense_label=record.sense_label,
                    evidence_texts=[e.quote for e in record.evidence],
                ),
            ),
            ("safe", check_safe_rules(record.fact_text)),
            ("fits_the_age", check_fits_age_rules(record.fact_text, topic_terms=subj_terms)),
            ("fun", check_fun_rules(record.fact_text)),
            ("neutral", check_neutral_rules(record.fact_text, record.entity_kind)),
        ):
            if not verdict.passed:
                boundary_failures.append(f"{chk_name}: {verdict.reason}")
        if boundary_failures:
            self._insert_audit(record, decision="rejected", reasons=boundary_failures, created_at=now)
            return False, "; ".join(boundary_failures), None

        # Hold any new fact citing the same evidence (snippet_id or server-fetched quote) as a recalled fact!
        rec_conflict = self._find_recalled_evidence_conflict(topic_id, record.evidence, match_quotes=True)
        if rec_conflict is not None:
            return self._hold_candidate_for_recalled_evidence(
                record,
                topic_id=topic_id,
                recalled_fact_id=rec_conflict[0],
                ev_ref=rec_conflict[1],
                now=now,
            )

        # Catalogue boundary near-duplicate refusal (checks BOTH active AND recalled tombstone facts!)
        n_hash = fact_norm_hash(record.fact_text)
        global_exact = self.db.query_all(
            "SELECT fact_id, fact_text, status FROM facts WHERE norm_hash = ? LIMIT 1",
            [n_hash],
        )
        if global_exact:
            reason = (
                f"Exact normalized duplicate of {global_exact[0]['status']} fact "
                f"({global_exact[0]['fact_id']}): '{global_exact[0]['fact_text']}'"
            )
            self._insert_audit(record, decision="refused_duplicate", reasons=[reason], created_at=now)
            return False, reason, None

        topic_existing = self.db.query_all(
            "SELECT fact_text, evidence_json, status FROM facts WHERE topic_id = ?",
            [topic_id],
        )
        if topic_existing:
            existing_recs: list[tuple[str, list[str]]] = []
            for row in topic_existing:
                raw_ev = row.get("evidence_json")
                snips: list[str] = []
                if isinstance(raw_ev, str) and raw_ev.strip():
                    try:
                        for ev_item in json.loads(raw_ev):
                            if isinstance(ev_item, dict) and ev_item.get("snippet_id"):
                                snips.append(f"{topic_id}:{ev_item['snippet_id']}")
                    except json.JSONDecodeError:
                        pass
                existing_recs.append((str(row["fact_text"]), snips))
            dedupe = DedupeChecker(
                existing_records=existing_recs,
                use_embeddings=self.use_embeddings_for_ingest_dedupe,
            )
            cand_snips = [f"{topic_id}:{e.snippet_id}" for e in record.evidence if e.snippet_id]
            dup_verdict = dedupe.check_and_add_if_new(
                record.fact_text,
                cited_snippets=cand_snips,
                record_on_pass=False,
            )
            if not dup_verdict.passed:
                reason = dup_verdict.reason or "Near-duplicate of an already stored fact."
                self._insert_audit(record, decision="refused_duplicate", reasons=[reason], created_at=now)
                return False, reason, None

        fact_id = f"fact_{n_hash[:16]}"
        ev_json = json.dumps([e.model_dump() for e in record.evidence], ensure_ascii=False)
        chk_json = record.checks.model_dump_json()

        self.db.execute_batch(
            [
                (
                    """
                    INSERT INTO facts (
                        fact_id, topic_id, fact_text, norm_hash, min_age, safety_level, fun_score,
                        status, evidence_json, checks_json, direct_cost_usd,
                        allocated_cost_per_kept_usd, generator_model, verifier_model, run_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        fact_id,
                        topic_id,
                        record.fact_text,
                        n_hash,
                        record.min_age,
                        record.safety_level,
                        record.fun_score,
                        ev_json,
                        chk_json,
                        record.direct_cost_usd,
                        record.allocated_cost_per_kept_usd,
                        record.generator_model,
                        record.verifier_model,
                        record.run_id,
                        now,
                    ],
                ),
                (
                    """
                    INSERT INTO candidate_audit (
                        audit_id, run_id, topic_query, resolved_topic, fact_text, decision,
                        checks_json, rejection_reasons_json, evidence_json, cost_usd, created_at
                    ) VALUES (?, ?, ?, ?, ?, 'kept', ?, '[]', ?, ?, ?)
                    """,
                    [
                        f"aud_{uuid.uuid4().hex[:14]}",
                        record.run_id,
                        record.topic_query,
                        record.resolved_topic,
                        record.fact_text,
                        chk_json,
                        ev_json,
                        record.allocated_cost_per_kept_usd or record.direct_cost_usd,
                        now,
                    ],
                ),
            ]
        )
        self.invalidate_cache(topic_id=topic_id)
        return True, None, fact_id

    def _insert_audit(
        self,
        record: FactCandidateRecord,
        *,
        decision: str,
        reasons: list[str],
        created_at: str,
    ) -> None:
        ev_json = json.dumps([e.model_dump() for e in record.evidence], ensure_ascii=False)
        chk_json = record.checks.model_dump_json()
        self.db.execute_batch(
            [
                (
                    """
                    INSERT INTO candidate_audit (
                        audit_id, run_id, topic_query, resolved_topic, fact_text, decision,
                        checks_json, rejection_reasons_json, evidence_json, cost_usd, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        f"aud_{uuid.uuid4().hex[:14]}",
                        record.run_id,
                        record.topic_query,
                        record.resolved_topic,
                        record.fact_text,
                        decision,
                        chk_json,
                        json.dumps(reasons, ensure_ascii=False),
                        ev_json,
                        record.direct_cost_usd,
                        created_at,
                    ],
                )
            ]
        )

    def recall_fact(self, fact_id: str, reason: str) -> dict[str, Any]:
        """Pull a wrong fact immediately and record an immutable recall reason.

        Idempotent: recalling an already-recalled fact returns the ORIGINAL tombstone
        (same recall_id/reason/timestamp, `already_recalled=True`) and writes nothing new,
        so a client retry after a network timeout never creates duplicate audit rows.
        """
        clean_reason = (reason or "").strip()
        if not clean_reason:
            raise ValueError("Recall reason must not be empty.")
        rows = self.db.query_all("SELECT fact_id, topic_id, status FROM facts WHERE fact_id = ?", [fact_id])
        if not rows:
            raise KeyError(f"Fact '{fact_id}' not found.")
        rec_topic_id = str(rows[0]["topic_id"])

        if rows[0]["status"] == "recalled":
            prior = self.db.query_all(
                "SELECT recall_id, reason, recalled_at FROM fact_recalls WHERE fact_id = ? ORDER BY recalled_at ASC LIMIT 1",
                [fact_id],
            )
            if prior:
                return {
                    "recall_id": prior[0]["recall_id"],
                    "fact_id": fact_id,
                    "status": "recalled",
                    "reason": prior[0]["reason"],
                    "recalled_at": prior[0]["recalled_at"],
                    "already_recalled": True,
                }

        recall_id = f"rec_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        self.db.execute_batch(
            [
                (
                    "UPDATE facts SET status = 'recalled' WHERE fact_id = ?",
                    [fact_id],
                ),
                (
                    "INSERT INTO fact_recalls (recall_id, fact_id, reason, recalled_at) VALUES (?, ?, ?, ?)",
                    [recall_id, fact_id, clean_reason, now],
                ),
            ]
        )
        # Immediate synchronous per-topic L1 cache eviction on this node (<1 ms);
        # multi-node workers converge within cache_ttl_seconds (60s).
        self.invalidate_cache(topic_id=rec_topic_id)
        return {
            "recall_id": recall_id,
            "fact_id": fact_id,
            "status": "recalled",
            "reason": clean_reason,
            "recalled_at": now,
            "already_recalled": False,
        }

    def get_fact_audit(self, fact_id: str) -> dict[str, Any]:
        """Return complete evidence, check verdicts, cost, and recall trail for a fact."""
        rows = self.db.query_all(
            """
            SELECT f.*, t.canonical_title, t.sense_label, t.entity_kind, t.wikidata_qid
            FROM facts f
            JOIN topics t ON t.topic_id = f.topic_id
            WHERE f.fact_id = ?
            """,
            [fact_id],
        )
        if not rows:
            raise KeyError(f"Fact '{fact_id}' not found.")
        row = rows[0]
        recalls = self.db.query_all(
            "SELECT recall_id, reason, recalled_at FROM fact_recalls WHERE fact_id = ? ORDER BY recalled_at ASC",
            [fact_id],
        )
        return {
            "fact_id": row["fact_id"],
            "topic_id": row["topic_id"],
            "canonical_title": row["canonical_title"],
            "sense_label": row["sense_label"],
            "entity_kind": row["entity_kind"],
            "wikidata_qid": row["wikidata_qid"],
            "fact_text": row["fact_text"],
            "status": row["status"],
            "min_age": row["min_age"],
            "safety_level": row["safety_level"],
            "fun_score": row["fun_score"],
            "evidence": json.loads(row["evidence_json"]),
            "checks": json.loads(row["checks_json"]),
            "direct_cost_usd": row["direct_cost_usd"],
            "allocated_cost_per_kept_usd": row["allocated_cost_per_kept_usd"],
            "generator_model": row["generator_model"],
            "verifier_model": row["verifier_model"],
            "run_id": row["run_id"],
            "created_at": row["created_at"],
            "recalls": recalls,
        }

    def list_candidate_audits(
        self,
        *,
        topic_query: str | None = None,
        decision: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if topic_query:
            clauses.append("LOWER(topic_query) = LOWER(?)")
            params.append(topic_query.strip())
        if decision:
            clauses.append("decision = ?")
            params.append(decision.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(min(200, max(1, limit)))
        rows = self.db.query_all(
            f"""
            SELECT audit_id, run_id, topic_query, resolved_topic, fact_text, decision,
                   checks_json, rejection_reasons_json, evidence_json, cost_usd, created_at
            FROM candidate_audit
            {where_sql}
            ORDER BY created_at DESC
            LIMIT ?
            """,
            params,
        )
        for r in rows:
            r["checks"] = json.loads(r.pop("checks_json"))
            r["rejection_reasons"] = json.loads(r.pop("rejection_reasons_json"))
            r["evidence"] = json.loads(r.pop("evidence_json"))
        return rows

    def fetch_facts(
        self,
        *,
        topic: str,
        reader_id: str,
        age: int | None = None,
        age_band: AgeBand = "6-12",
        strictness: Strictness = "standard",
        sense: str | None = None,
        limit: int = 5,
    ) -> FetchResponse:
        """Serve best unseen matching facts in milliseconds with zero LLM calls."""
        t0 = time.perf_counter()
        snap = self._get_l1()
        m_res = snap.matcher.match(topic, sense_filter=sense)

        if not m_res.matched_topic_ids:
            miss_kind = "sense_not_found" if m_res.match_strategy == "sense_miss" else "unknown_topic"
            queued = False
            if miss_kind == "unknown_topic":
                norm_miss = normalize_alias_key(topic)
                if norm_miss and len(norm_miss) >= 2:
                    now_q = utc_now_iso()
                    self.db.execute_batch(
                        [
                            (
                                """
                                INSERT INTO topic_miss_queue (
                                    topic_norm, raw_query, miss_count, first_requested_at, last_requested_at, status
                                ) VALUES (?, ?, 1, ?, ?, 'queued')
                                ON CONFLICT(topic_norm) DO UPDATE SET
                                    miss_count = topic_miss_queue.miss_count + 1,
                                    last_requested_at = excluded.last_requested_at
                                """,
                                [norm_miss[:80], topic.strip()[:120], now_q, now_q],
                            )
                        ]
                    )
                    queued = True
            return FetchResponse(
                query=topic,
                reader_id=reader_id,
                hit=False,
                miss_reason=miss_kind,
                match_strategy=m_res.match_strategy,
                ambiguous=m_res.ambiguous,
                available_senses=m_res.available_senses,
                queued_for_generation=queued,
                facts=[],
                server_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        max_age = resolve_max_age(age, age_band)
        allowed_safety = {"strict"} if strictness == "strict" else {"strict", "standard"}

        # Gather active candidates across matched topic_id(s) via O(1) per-topic LRU cache
        pool: list[dict[str, Any]] = []
        for tid in m_res.matched_topic_ids:
            pool.extend(self.get_active_facts_for_topic(tid))

        if not pool:
            return FetchResponse(
                query=topic,
                reader_id=reader_id,
                hit=False,
                miss_reason="no_active_facts",
                match_strategy=m_res.match_strategy,
                matched_topic_ids=m_res.matched_topic_ids,
                ambiguous=m_res.ambiguous,
                available_senses=m_res.available_senses,
                facts=[],
                server_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        filtered = [
            f
            for f in pool
            if int(f["min_age"]) <= max_age and f["safety_level"] in allowed_safety
        ]
        if not filtered:
            return FetchResponse(
                query=topic,
                reader_id=reader_id,
                hit=False,
                miss_reason="filtered_out",
                match_strategy=m_res.match_strategy,
                matched_topic_ids=m_res.matched_topic_ids,
                ambiguous=m_res.ambiguous,
                available_senses=m_res.available_senses,
                facts=[],
                server_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Read durable reader_seen from DB and claim unseen facts atomically with refill on lost races.
        #
        # Scoped to THIS request's candidate fact_ids rather than the reader's whole history:
        # an unscoped `WHERE reader_id = ?` is O(lifetime history) on every fetch, so a reader who
        # has seen 10,000 facts would pay a 10,000-row read to serve 5. Because `reader_seen` is keyed
        # PRIMARY KEY (reader_id, fact_id), each scoped lookup is an index seek and the cost becomes
        # O(candidates for this topic) - bounded and independent of how long the reader has used the
        # service. Chunked so the parameter count stays well inside SQLite's variable limit.
        candidate_ids = [str(f["fact_id"]) for f in filtered]
        seen_ids: set[str] = set()
        for start in range(0, len(candidate_ids), _SEEN_LOOKUP_CHUNK):
            chunk = candidate_ids[start : start + _SEEN_LOOKUP_CHUNK]
            placeholders = ", ".join("?" for _ in chunk)
            seen_rows = self.db.query_all(
                f"SELECT fact_id FROM reader_seen WHERE reader_id = ? AND fact_id IN ({placeholders})",
                [reader_id, *chunk],
            )
            seen_ids.update(str(r["fact_id"]) for r in seen_rows)
        unseen = [f for f in filtered if f["fact_id"] not in seen_ids]

        if not unseen:
            return FetchResponse(
                query=topic,
                reader_id=reader_id,
                hit=False,
                miss_reason="all_seen",
                match_strategy=m_res.match_strategy,
                matched_topic_ids=m_res.matched_topic_ids,
                ambiguous=m_res.ambiguous,
                available_senses=m_res.available_senses,
                facts=[],
                server_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Rank best facts first across matched senses: fun_score DESC, deterministic fact_id ASC
        unseen.sort(key=lambda r: (-int(r["fun_score"]), str(r["fact_id"])))
        target_k = min(10, max(1, limit))
        chosen: list[dict[str, Any]] = []
        cursor = 0
        now = utc_now_iso()

        while len(chosen) < target_k and cursor < len(unseen):
            need = target_k - len(chosen)
            attempt_slice = unseen[cursor : cursor + need]
            cursor += len(attempt_slice)
            won_ids = self.db.claim_unseen_facts(
                reader_id=reader_id,
                fact_ids=[str(f["fact_id"]) for f in attempt_slice],
                seen_at=now,
            )
            for f in attempt_slice:
                if str(f["fact_id"]) in won_ids:
                    chosen.append(f)

        if not chosen:
            return FetchResponse(
                query=topic,
                reader_id=reader_id,
                hit=False,
                miss_reason="all_seen",
                match_strategy=m_res.match_strategy,
                matched_topic_ids=m_res.matched_topic_ids,
                ambiguous=m_res.ambiguous,
                available_senses=m_res.available_senses,
                facts=[],
                server_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        served = [
            ServedFact(
                fact_id=f["fact_id"],
                topic_id=f["topic_id"],
                topic_title=snap.topics_by_id[f["topic_id"]]["canonical_title"],
                sense_label=snap.topics_by_id[f["topic_id"]]["sense_label"],
                fact_text=f["fact_text"],
                min_age=int(f["min_age"]),
                safety_level=f["safety_level"],
                fun_score=int(f["fun_score"]),
            )
            for f in chosen
        ]
        return FetchResponse(
            query=topic,
            reader_id=reader_id,
            hit=True,
            miss_reason=None,
            match_strategy=m_res.match_strategy,
            matched_topic_ids=m_res.matched_topic_ids,
            ambiguous=m_res.ambiguous,
            available_senses=m_res.available_senses,
            facts=served,
            server_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def sync_wikidata_aliases(self, aliases_json_path: Path) -> dict[str, int]:
        """Reconcile the Wikidata alias file into `topic_aliases` on every boot.

        `seed_from_jsonl` returns early as soon as the `facts` table is non-empty, so any alias
        added to the JSON after the first deploy never reached an already-populated database:
        the change was correct in the file and completely inert in production. Alias rows do not
        depend on facts, so they are reconciled separately here, every start.

        Idempotent and additive: `INSERT OR IGNORE` against `PRIMARY KEY (alias_norm, topic_id)`
        means re-running changes nothing, and an alias is never removed - deletions stay a
        deliberate manual act rather than a side effect of editing a file.

        `alias_rows_attempted` counts statements SENT, not rows created: `INSERT OR IGNORE` gives
        no cheap way to distinguish a new row from an existing one, and on a warm catalogue almost
        every attempt is a no-op. Do not read it as "aliases added".

        Rows are stamped `alias_source='alias_file'` rather than `'wikidata_alias'`, because
        `samples/wikidata_aliases.json` now also holds hand-added everyday names ("bull", "heifer")
        that no Wikidata query returned. Labelling those as Wikidata-sourced would misstate their
        provenance in the audit trail.
        """
        if not aliases_json_path.exists():
            return {"alias_rows_attempted": 0, "topics_matched": 0}
        qid_aliases: dict[str, list[str]] = json.loads(aliases_json_path.read_text(encoding="utf-8"))
        if not qid_aliases:
            return {"alias_rows_attempted": 0, "topics_matched": 0}

        rows = self.db.query_all("SELECT topic_id, wikidata_qid FROM topics WHERE wikidata_qid IS NOT NULL")
        by_qid: dict[str, list[str]] = {}
        for r in rows:
            by_qid.setdefault(str(r["wikidata_qid"]), []).append(str(r["topic_id"]))

        stmts: list[tuple[str, list[Any]]] = []
        matched_topics: set[str] = set()
        for qid, aliases in qid_aliases.items():
            for topic_id in by_qid.get(qid, []):
                matched_topics.add(topic_id)
                for alias in aliases or []:
                    norm_a = normalize_alias_key(alias)
                    if norm_a:
                        stmts.append(
                            (
                                "INSERT OR IGNORE INTO topic_aliases (alias_norm, topic_id, alias_source) VALUES (?, ?, ?)",
                                [norm_a, topic_id, "alias_file"],
                            )
                        )
        if stmts:
            self.db.execute_batch(stmts)
            self.invalidate_cache()
        return {"alias_rows_attempted": len(stmts), "topics_matched": len(matched_topics)}

    def seed_from_jsonl(
        self,
        jsonl_path: Path,
        aliases_json_path: Path | None = None,
    ) -> dict[str, int]:
        """Idempotently seed an empty catalogue from Part 1 JSONL + Wikidata aliases."""
        existing = self.db.query_all("SELECT COUNT(*) AS cnt FROM facts")
        if existing and int(existing[0]["cnt"]) > 0:
            return {"seeded_kept": 0, "seeded_rejected": 0, "already_populated": 1}

        qid_aliases: dict[str, list[str]] = {}
        if aliases_json_path and aliases_json_path.exists():
            qid_aliases = json.loads(aliases_json_path.read_text(encoding="utf-8"))

        kept_cnt = 0
        rej_cnt = 0
        if not jsonl_path.exists():
            return {"seeded_kept": 0, "seeded_rejected": 0, "already_populated": 0}

        # Pre-verified JSONL already passed Part 1 semantic dedupe; build all SQL inserts in one atomic batch
        # so seeding local SQLite takes <15 ms and seeding remote Turso takes 1 HTTP round-trip (<1.5 s).
        now = utc_now_iso()
        batch_stmts: list[tuple[str, list[Any]]] = []
        seen_topics: set[str] = set()
        seen_alias_pairs: set[tuple[str, str]] = set()
        seen_hashes: set[str] = set()

        for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            rec = FactCandidateRecord.model_validate_json(line)
            topic_id = make_topic_id(rec.resolved_topic, rec.sense_label)
            if topic_id not in seen_topics:
                seen_topics.add(topic_id)
                batch_stmts.append(
                    (
                        """
                        INSERT INTO topics (topic_id, canonical_title, sense_label, entity_kind, wikidata_qid, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(topic_id) DO UPDATE SET
                            wikidata_qid = COALESCE(excluded.wikidata_qid, topics.wikidata_qid)
                        """,
                        [topic_id, rec.resolved_topic, rec.sense_label, rec.entity_kind, rec.wikidata_qid, now],
                    )
                )

            base_title = re.sub(r"\s*\([^)]+\)", "", rec.resolved_topic).strip()
            extra = list(qid_aliases.get(rec.wikidata_qid or "") or qid_aliases.get(f"title:{rec.resolved_topic}", []))
            alias_pairs = [
                (rec.resolved_topic, "canonical"),
                (base_title, "canonical_base"),
                (rec.topic_query, "raw_query"),
                *((a, "wikidata_alias") for a in extra if a),
            ]
            if rec.entity_kind == "living_person":
                parts = re.findall(r"[a-z]+", base_title.lower())
                if len(parts) >= 2 and len(parts[-1]) >= 4:
                    alias_pairs.append((parts[-1], "person_surname"))
            is_planet_sense = bool(rec.sense_label and "planet" in rec.sense_label.lower())
            for raw_a, src in alias_pairs:
                norm_a = normalize_alias_key(raw_a)
                if not norm_a or len(norm_a) > 60 or (norm_a, topic_id) in seen_alias_pairs:
                    continue
                if is_planet_sense and norm_a in CROSS_MYTH_PLANET_ALIASES:
                    continue
                seen_alias_pairs.add((norm_a, topic_id))
                batch_stmts.append(
                    (
                        "INSERT OR IGNORE INTO topic_aliases (alias_norm, topic_id, alias_source) VALUES (?, ?, ?)",
                        [norm_a, topic_id, src],
                    )
                )

            ev_json = json.dumps([e.model_dump() for e in rec.evidence], ensure_ascii=False)
            chk_json = rec.checks.model_dump_json()

            if rec.decision == "kept" and rec.checks.all_passed:
                n_hash = fact_norm_hash(rec.fact_text)
                if n_hash in seen_hashes:
                    rej_cnt += 1
                    continue
                seen_hashes.add(n_hash)
                fact_id = f"fact_{n_hash[:16]}"
                batch_stmts.append(
                    (
                        """
                        INSERT INTO facts (
                            fact_id, topic_id, fact_text, norm_hash, min_age, safety_level, fun_score,
                            status, evidence_json, checks_json, direct_cost_usd,
                            allocated_cost_per_kept_usd, generator_model, verifier_model, run_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            fact_id,
                            topic_id,
                            rec.fact_text,
                            n_hash,
                            rec.min_age,
                            rec.safety_level,
                            rec.fun_score,
                            ev_json,
                            chk_json,
                            rec.direct_cost_usd,
                            rec.allocated_cost_per_kept_usd,
                            rec.generator_model,
                            rec.verifier_model,
                            rec.run_id,
                            now,
                        ],
                    )
                )
                batch_stmts.append(
                    (
                        """
                        INSERT INTO candidate_audit (
                            audit_id, run_id, topic_query, resolved_topic, fact_text, decision,
                            checks_json, rejection_reasons_json, evidence_json, cost_usd, created_at
                        ) VALUES (?, ?, ?, ?, ?, 'kept', ?, '[]', ?, ?, ?)
                        """,
                        [
                            f"aud_{uuid.uuid4().hex[:14]}",
                            rec.run_id,
                            rec.topic_query,
                            rec.resolved_topic,
                            rec.fact_text,
                            chk_json,
                            ev_json,
                            rec.allocated_cost_per_kept_usd or rec.direct_cost_usd,
                            now,
                        ],
                    )
                )
                kept_cnt += 1
            else:
                reasons = rec.rejection_reasons or rec.checks.failure_reasons()
                batch_stmts.append(
                    (
                        """
                        INSERT INTO candidate_audit (
                            audit_id, run_id, topic_query, resolved_topic, fact_text, decision,
                            checks_json, rejection_reasons_json, evidence_json, cost_usd, created_at
                        ) VALUES (?, ?, ?, ?, ?, 'rejected', ?, ?, ?, ?, ?)
                        """,
                        [
                            f"aud_{uuid.uuid4().hex[:14]}",
                            rec.run_id,
                            rec.topic_query,
                            rec.resolved_topic,
                            rec.fact_text,
                            chk_json,
                            json.dumps(reasons, ensure_ascii=False),
                            ev_json,
                            rec.direct_cost_usd,
                            now,
                        ],
                    )
                )
                rej_cnt += 1

        self.db.execute_batch(batch_stmts)
        self.invalidate_cache()

        return {"seeded_kept": kept_cnt, "seeded_rejected": rej_cnt, "already_populated": 0}
