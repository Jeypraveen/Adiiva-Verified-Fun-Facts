"""Data schemas for Part 1 (Generate & Verify), derived strictly from docs/requirements.md.

Every candidate (kept or rejected) carries:
- all 7 check decisions (with mandatory non-empty reasons on every failed check),
- auditable evidence citations (1 to 3 source snippets per fact),
- min_age (6..12), safety_level ("strict" | "standard" | "unsafe"), fun_score (1..5),
- direct call cost and (for kept facts) full all-in allocated cost per kept fact.
"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, model_validator

EntityKind = Literal[
    "general",
    "ambiguous_sense",
    "fiction",
    "living_person",
    "place",
    "religious_or_belief",
    "thin",
]

SafetyLevel = Literal["strict", "standard", "unsafe"]
DedupeScope = Literal["catalogue", "batch_only"]


class EvidenceSnippet(BaseModel):
    """A single retrieved encyclopedic sentence or structured claim used as untrusted data."""

    snippet_id: str = Field(..., description="Short handle such as S1, S2, or WD1")
    source_url: str
    source_title: str
    revision_or_qid: str = Field(..., description="Wikipedia revid or Wikidata QID for auditability")
    quote: str = Field(..., description="Sanitized verbatim text from the source")


class CheckVerdict(BaseModel):
    """Result of one check; failed checks MUST record a concrete human-readable reason."""

    passed: bool
    reason: str | None = None

    @model_validator(mode="after")
    def _require_reason_on_failure(self) -> "CheckVerdict":
        if not self.passed and (not self.reason or not self.reason.strip()):
            raise ValueError("A failed check must record a non-empty failure reason.")
        return self


class SevenChecks(BaseModel):
    """All seven mandatory checks from docs/requirements.md Section 2."""

    true: CheckVerdict
    safe: CheckVerdict
    fun: CheckVerdict
    fits_the_age: CheckVerdict
    clear_on_its_own: CheckVerdict
    neutral: CheckVerdict
    new: CheckVerdict

    @property
    def all_passed(self) -> bool:
        return (
            self.true.passed
            and self.safe.passed
            and self.fun.passed
            and self.fits_the_age.passed
            and self.clear_on_its_own.passed
            and self.neutral.passed
            and self.new.passed
        )

    def failure_reasons(self) -> list[str]:
        reasons: list[str] = []
        for name in (
            "true",
            "safe",
            "fun",
            "fits_the_age",
            "clear_on_its_own",
            "neutral",
            "new",
        ):
            verdict: CheckVerdict = getattr(self, name)
            if not verdict.passed:
                reasons.append(f"{name}: {verdict.reason}")
        return reasons


class CallCostRecord(BaseModel):
    """Real telemetry for a single LLM call (including retries and failed attempts)."""

    stage: Literal["generate", "verify", "eval_judge"]
    provider: Literal["groq", "gemini"]
    model: str
    attempt: int = 1
    cache_hit: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    paid_cost_usd: float = 0.0
    succeeded: bool = True
    error_type: str | None = None


class FactCandidateRecord(BaseModel):
    """One candidate line in the JSONL output (both kept facts and rejected candidates)."""

    run_id: str
    topic_query: str
    resolved_topic: str
    sense_label: str | None = None
    entity_kind: EntityKind = "general"
    wikidata_qid: str | None = None
    fact_text: str
    decision: Literal["kept", "rejected"]
    rank: int | None = None
    checks: SevenChecks
    rejection_reasons: list[str] = Field(default_factory=list)
    min_age: int = Field(ge=6, le=12, default=8)
    safety_level: SafetyLevel = "standard"
    fun_score: int = Field(ge=1, le=5, default=3)
    evidence: list[EvidenceSnippet] = Field(default_factory=list)
    direct_cost_usd: float = 0.0
    allocated_cost_per_kept_usd: float | None = None
    generator_model: str
    verifier_model: str


class ResolvedTopicSense(BaseModel):
    """A resolved topic (or one sense of an ambiguous topic like Mercury)."""

    raw_query: str
    canonical_title: str
    sense_label: str | None = None
    wikidata_qid: str | None = None
    wikipedia_url: str | None = None
    wikipedia_revid: str | None = None
    entity_kind: EntityKind = "general"
    is_ambiguous_sense: bool = False
    aliases: list[str] = Field(default_factory=list)
    snippets: list[EvidenceSnippet] = Field(default_factory=list)


class TopicRunResult(BaseModel):
    """Full result of running Part 1 on a single user topic query."""

    run_id: str
    topic_query: str
    is_ambiguous: bool = False
    resolved_senses: list[str] = Field(default_factory=list)
    kept_facts: list[FactCandidateRecord] = Field(default_factory=list)
    rejected_candidates: list[FactCandidateRecord] = Field(default_factory=list)
    call_ledger: list[CallCostRecord] = Field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_reasoning_tokens: int = 0
    total_cost_usd: float = 0.0
    cost_per_1000_kept_usd: float | None = None
    cached_result: bool = False
