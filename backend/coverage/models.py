"""
Data models for the coverage analysis / active-learning tooling.
"""

from dataclasses import dataclass, field

MIN_SAMPLE_SIZE_FOR_CONFIDENCE = 50  # below this, frequency-ranked findings are noise


@dataclass
class UnmatchedTermStat:
    """A normalized term that was repeatedly extracted but never resolved (ignored)."""
    normalized_term: str
    occurrence_count: int
    sample_raw_terms: list[str]
    best_similarity_seen: float
    best_candidate_seen: str | None


@dataclass
class ReviewRequiredStat:
    """A raw term that repeatedly required human review."""
    raw_term: str
    normalized_term: str | None
    occurrence_count: int
    avg_score: float
    most_common_candidate: str | None


@dataclass
class DictionaryAdditionCandidate:
    """One candidate dictionary entry, derived from repeated unmatched extractions."""
    extracted_term: str
    normalized_term: str
    top_candidates: list[dict]  # [{"term": ..., "similarity": ...}]
    occurrence_count: int
    priority: str  # "HIGH" | "MEDIUM" | "LOW"


@dataclass
class AliasSuggestion:
    """A suggested alias: a term that consistently resolves to the same canonical
    concept, but only at weak similarity — evidence it should be an indexed alias."""
    suggested_alias: str
    canonical_term: str
    canonical_id: str | None
    supporting_evidence_count: int
    avg_similarity: float


@dataclass
class CoverageMetrics:
    timestamp: str
    total_candidates: int
    dictionary_hit_rate: float
    alias_hit_rate: float
    review_required_rate: float
    coverage_gap_rate: float


@dataclass
class BottleneckEntry:
    name: str
    estimated_impact: str  # "HIGH" | "MEDIUM" | "LOW"
    evidence_count: int
    description: str


@dataclass
class DraftEvalCase:
    """
    A candidate eval case auto-generated from a logged production transcript.
    NOT ground truth — suggested_expected_terms reflects what the system itself
    guessed, which is exactly what needs independent verification. A human must
    confirm or correct each one before it is promoted into the trusted eval set.
    """
    case_id: str
    whisper_transcript: str
    suggested_expected_terms: list[dict] = field(default_factory=list)
    priority_reason: str = ""
    status: str = "needs_review"
    source: str = "production_audit_log"
