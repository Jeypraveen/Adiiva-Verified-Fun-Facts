"""Re-run every deterministic ($0, no LLM) rule on the committed sample facts.

Why this exists: after any edit to src/checks.py we must know that the kept facts in
samples/ten_topics.jsonl would still pass the rule layer. It uses each record's own stored
evidence quotes, so it needs no network, no API key and no database.

Usage: python -m scripts.check_sample_rules
Exit code 0 only when every kept fact passes every deterministic rule.
"""

from __future__ import annotations

import json
import re
import sys

from src.checks import (
    check_clear_on_its_own_rules,
    check_fits_age_rules,
    check_fun_rules,
    check_neutral_rules,
    check_safe_rules,
    check_true_citation_rules,
)
from src.config import PROJECT_ROOT
from src.models import FactCandidateRecord


def run_deterministic_rules_on_kept_samples() -> tuple[int, list[tuple[str, str, str]]]:
    """Return (kept_fact_count, failures) where failures = (topic, fact_text, 'check: reason')."""
    aliases_path = PROJECT_ROOT / "samples" / "wikidata_aliases.json"
    qid_aliases = json.loads(aliases_path.read_text(encoding="utf-8")) if aliases_path.exists() else {}

    kept = 0
    failures: list[tuple[str, str, str]] = []
    for raw in (PROJECT_ROOT / "samples" / "ten_topics.jsonl").read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        rec = FactCandidateRecord.model_validate_json(raw)
        if rec.decision != "kept":
            continue
        kept += 1
        snippet_map = {e.snippet_id: e for e in rec.evidence}
        cited = [e.snippet_id for e in rec.evidence]
        base_title = re.sub(r"\s*\([^)]+\)", "", rec.resolved_topic).strip()
        extra = list(qid_aliases.get(rec.wikidata_qid or "") or [])
        subject_terms = [rec.resolved_topic, base_title, rec.topic_query, *extra]

        verdicts = {
            "true": check_true_citation_rules(fact_text=rec.fact_text, cited_ids=cited, snippet_map=snippet_map),
            "safe": check_safe_rules(rec.fact_text),
            "fun": check_fun_rules(rec.fact_text),
            "fits_the_age": check_fits_age_rules(rec.fact_text, topic_terms=subject_terms),
            "clear_on_its_own": check_clear_on_its_own_rules(
                fact_text=rec.fact_text,
                subject_terms=subject_terms,
                is_ambiguous_sense=bool(rec.sense_label),
                sense_label=rec.sense_label,
                evidence_texts=[e.quote for e in rec.evidence],
            ),
            "neutral": check_neutral_rules(rec.fact_text, rec.entity_kind),
        }
        for name, verdict in verdicts.items():
            if not verdict.passed:
                failures.append((rec.topic_query, rec.fact_text, f"{name}: {verdict.reason}"))
    return kept, failures


def main() -> int:
    kept, failures = run_deterministic_rules_on_kept_samples()
    print(f"kept sample facts checked: {kept}")
    print(f"facts failing at least one deterministic rule: {len({f[1] for f in failures})}")
    for topic, text, why in failures:
        print(f"  FAIL [{topic}] {text} -> {why}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
