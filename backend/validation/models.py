"""
Data models for the Clinical Validation phase.

Two distinct artifacts:
  - ReviewPackage : everything a clinician needs to review one case, built
                    by reconstructing from existing audit logs (no new LLM
                    calls — see backend.validation.package_builder).
  - HumanReview   : the clinician's judgment on a ReviewPackage. Nested into
                    correction_review / soap_review because a clinician can
                    accept the corrections while rejecting the SOAP note, or
                    vice versa — collapsing them into one flat judgment would
                    lose exactly the signal Phase 3's metrics need.
"""

from dataclasses import dataclass, field

EDIT_TYPES = ("none", "minor", "major", "rejected")

# The canonical section vocabulary — matches backend.soap.models.ClinicalStructure
# field names exactly, so error items can be joined back to structured_output
# without a separate mapping table.
SECTIONS = (
    "medications", "conditions", "procedures", "symptoms",
    "allergies", "vitals", "assessment_items", "plan_items",
)

# Phase 5 weighted priority triggers, as specified.
PRIORITY_WEIGHTS = {
    "review_required": 5,
    "low_margin": 4,
    "flagged": 4,
    "multiple_corrections": 2,
    "identity_protection": 1,
}


@dataclass
class CorrectionRecord:
    original_term: str
    corrected_term: str
    similarity: float


@dataclass
class ReviewRequiredItem:
    raw_term: str
    suggested_term: str | None
    similarity: float | None
    reason: str


@dataclass
class AuditSummary:
    total_candidates: int
    corrected_count: int
    flagged_count: int
    review_required_count: int
    identity_protected_count: int
    ignored_count: int
    alias_matched_count: int


@dataclass
class ReviewPackage:
    case_id: str
    raw_transcript: str
    corrected_transcript: str
    corrections: list[CorrectionRecord] = field(default_factory=list)
    structured_output: dict = field(default_factory=dict)
    soap_note: dict = field(default_factory=dict)
    review_required_items: list[ReviewRequiredItem] = field(default_factory=list)
    audit_summary: AuditSummary | None = None
    priority_flags: list[str] = field(default_factory=list)
    priority_score: int = 0
    created_at: str = ""
    # Every candidate from extraction_audit_log for this case, not just the
    # ones that became a correction or review flag — added so explainability
    # views can show "ignored"/"identity_protected" candidates too, not just
    # successes. Plain dicts (same pattern already used for structured_output/
    # soap_note above) since this is a read-through of already-persisted
    # columns, not a new shape.
    candidate_audit_log: list[dict] = field(default_factory=list)


@dataclass
class SectionedEditItem:
    section: str  # one of SECTIONS
    description: str


@dataclass
class CorrectionReview:
    edit_type: str  # one of EDIT_TYPES
    edits: list[dict] = field(default_factory=list)
    notes: str = ""


@dataclass
class SoapReview:
    edit_type: str  # one of EDIT_TYPES
    major_errors: list[SectionedEditItem] = field(default_factory=list)
    minor_edits: list[SectionedEditItem] = field(default_factory=list)
    missing_information: list[SectionedEditItem] = field(default_factory=list)
    hallucinated_information: list[SectionedEditItem] = field(default_factory=list)
    review_notes: str = ""


@dataclass
class HumanReview:
    case_id: str
    correction_review: CorrectionReview
    soap_review: SoapReview
    reviewer_id: str | None = None
    reviewed_at: str = ""
    review_time_seconds: float | None = None
