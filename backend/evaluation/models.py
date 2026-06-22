"""
Data models for the correction pipeline evaluation framework.
"""

from dataclasses import dataclass, field

# Outcome buckets for the final per-term confusion classification.
OUTCOME_CORRECT_AUTO_CORRECT = "correct_auto_correct"
OUTCOME_WRONG_AUTO_CORRECT = "wrong_auto_correct"        # highest-risk failure
OUTCOME_SPURIOUS_AUTO_CORRECT = "spurious_auto_correct"
OUTCOME_SILENT_MISS = "silent_miss"
OUTCOME_CORRECTLY_FLAGGED = "correctly_flagged"
OUTCOME_INCORRECTLY_FLAGGED = "incorrectly_flagged"
OUTCOME_CORRECTLY_IGNORED = "correctly_ignored"

# Failure category fault-tree (ordered — attribute to the earliest stage that broke).
FAILURE_DICTIONARY_COVERAGE = "dictionary_coverage"
FAILURE_EXTRACTION = "extraction"
FAILURE_NORMALIZATION = "normalization"
FAILURE_RETRIEVAL = "retrieval"
FAILURE_THRESHOLD = "threshold"


@dataclass
class ExpectedTerm:
    """Ground truth for one medical term within an eval case."""
    raw_span: str
    expected_normalized: str
    expected_canonical_term: str
    expected_canonical_id: str | None  # None for deliberate coverage-gap test cases
    category: str
    should_correct: bool
    error_type: str  # "word_split" | "phonetic_substitution" | "spelling_drift" |
                      # "salt_form" | "combo_ingredient" | "coverage_gap" | "none"


@dataclass
class EvalCase:
    """One evaluation case: a transcript with term-level ground truth."""
    case_id: str
    source: str  # "synthetic_tts" | "real_recording" | "production_audit_log"
    whisper_transcript: str
    ground_truth_transcript: str
    expected_terms: list[ExpectedTerm] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    audio_path: str | None = None


@dataclass
class TermOutcome:
    """Result of scoring one expected_term against an actual pipeline run."""
    case_id: str
    raw_span: str
    expected_canonical_term: str
    should_correct: bool
    actual_action: str | None
    actual_corrected_term: str | None
    actual_similarity: float | None
    outcome: str
    failure_category: str | None
    matched_via: str | None = None  # "canonical_name" | "alias"


@dataclass
class StageMetrics:
    extraction_recall: float
    extraction_precision: float
    raw_term_fidelity_rate: float
    normalization_accuracy: float
    retrieval_accuracy_at_1: float
    retrieval_recall_at_k: float
    alias_contribution_rate: float = float("nan")


@dataclass
class EvalReport:
    eval_set_version: str
    pipeline_version: str
    timestamp: str
    num_cases: int
    term_outcomes: list[TermOutcome]
    stage_metrics: StageMetrics
    confusion_counts: dict[str, int]
    failure_category_counts: dict[str, int]
    wrong_auto_correct_rate: float
