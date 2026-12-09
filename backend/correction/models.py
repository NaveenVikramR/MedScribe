"""
Data models for the Medical Terminology Correction Service.
"""

from dataclasses import dataclass, field


@dataclass
class CorrectionConfig:
    """Threshold configuration for the correction engine."""
    auto_correct_threshold: float = 0.90
    review_threshold: float = 0.80
    confidence_threshold: float = 0.70
    margin_threshold: float = 0.05  # min gap between top1/top2 similarity to auto-correct
    top_k: int = 3
    # Write the matched ingredient alias (e.g. "Lisinopril") instead of the
    # combination product it belongs to ("Lisinopril and Hydrochlorothiazide").
    # False reproduces the legacy behaviour (see docs/AUDIT.md, G4).
    use_alias_replacement: bool = True
    # Measure the margin against the best runner-up that would write DIFFERENT
    # text. Two ids with the same surface (927 duplicated terms) or two
    # combinations sharing an ingredient are not ambiguous. False = legacy
    # (runner-up = second hit, whatever it writes; docs/AUDIT.md, G5).
    margin_over_distinct_outputs: bool = True
    # Raw-span gate (docs/RAW_SPAN_GATE_PLAN.md): the raw transcript span must
    # itself support the edit, judged on characters alone (backend.correction.
    # raw_span). A value < 0 disables that part; both default to off, which
    # reproduces every result published before the gate existed.
    raw_span_min_sim: float = -1.0
    raw_span_min_margin: float = -1.0


@dataclass
class ExtractionCandidate:
    """
    A medical term candidate as extracted by the LLM.

    raw_term:        Verbatim span as it appears in the transcript — used as
                      the regex replacement target. Must be an exact substring
                      of the source transcript.
    normalized_term: The LLM's best guess at the canonical term — used only
                      as the RAG search key, never inserted into the transcript.
    category:        "medication" | "disease" | "treatment" | "unknown"
    confidence:       LLM's self-assessed confidence in normalized_term, 0.0-1.0.
    """
    raw_term: str
    normalized_term: str
    category: str
    confidence: float
    model: str | None = None  # extractor model identifier, for drift monitoring


@dataclass
class AppliedCorrection:
    """A correction that was applied to the transcript."""
    original_term: str
    corrected_term: str
    category: str
    similarity: float
    term_id: str


@dataclass
class ReviewFlag:
    """A candidate term that needs human review."""
    original_term: str
    suggested_term: str
    category: str
    similarity: float
    reason: str


@dataclass
class CandidateAudit:
    """Audit record for every candidate extracted from the transcript."""
    raw_term: str
    action: str  # "corrected" | "flagged" | "ignored" | "identity_protected" | "review_required"
    similarity: float
    matched_term: str | None = None
    category: str | None = None
    normalized_term: str | None = None
    confidence: float | None = None
    matched_via: str | None = None  # "canonical_name" | "alias"
    top1_term: str | None = None
    top1_score: float | None = None
    top2_term: str | None = None
    top2_score: float | None = None
    margin: float | None = None
    identity_protected: bool = False
    review_required: bool = False
    model: str | None = None  # extractor model identifier, for drift monitoring
    raw_span_sim: float | None = None      # raw span vs written text (only when the raw-span gate is on)
    raw_span_margin: float | None = None


@dataclass
class CorrectionResult:
    """Full output of the correction pipeline, ready for SOAP note generation."""
    original_transcript: str
    corrected_transcript: str
    corrections: list[AppliedCorrection] = field(default_factory=list)
    review_flags: list[ReviewFlag] = field(default_factory=list)
    audit_log: list[CandidateAudit] = field(default_factory=list)
    candidates_extracted: int = 0
