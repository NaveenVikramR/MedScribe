"""
Pydantic response models — 1:1 mirrors of the existing dataclasses in
backend.correction.models / backend.soap.models / backend.validation.models.
No new fields, no renamed fields: these exist purely as the HTTP-serializable
shape of data the pipeline already produces.
"""

from pydantic import BaseModel


class AppliedCorrectionOut(BaseModel):
    original_term: str
    corrected_term: str
    category: str
    similarity: float
    term_id: str


class ReviewFlagOut(BaseModel):
    original_term: str
    suggested_term: str
    category: str
    similarity: float
    reason: str


class CandidateAuditOut(BaseModel):
    raw_term: str
    action: str
    similarity: float
    matched_term: str | None = None
    category: str | None = None
    normalized_term: str | None = None
    confidence: float | None = None
    matched_via: str | None = None
    top1_term: str | None = None
    top1_score: float | None = None
    top2_term: str | None = None
    top2_score: float | None = None
    margin: float | None = None
    identity_protected: bool = False
    review_required: bool = False
    model: str | None = None


class MedicationItemOut(BaseModel):
    name: str
    dosage: str | None = None
    frequency: str | None = None
    route: str | None = None


class ConditionItemOut(BaseModel):
    name: str
    status: str = "active"


class ProcedureItemOut(BaseModel):
    name: str
    timing: str | None = None
    status: str = "completed"


class SymptomItemOut(BaseModel):
    name: str
    duration: str | None = None
    severity: str | None = None


class AllergyItemOut(BaseModel):
    allergen: str
    reaction: str | None = None


class VitalItemOut(BaseModel):
    name: str
    value: str
    unit: str | None = None


class AssessmentItemOut(BaseModel):
    text: str


class PlanItemOut(BaseModel):
    text: str


class ClinicalStructureOut(BaseModel):
    medications: list[MedicationItemOut] = []
    conditions: list[ConditionItemOut] = []
    procedures: list[ProcedureItemOut] = []
    symptoms: list[SymptomItemOut] = []
    allergies: list[AllergyItemOut] = []
    vitals: list[VitalItemOut] = []
    assessment_items: list[AssessmentItemOut] = []
    plan_items: list[PlanItemOut] = []
    model: str | None = None


class SoapNoteOut(BaseModel):
    subjective: str
    objective: str
    assessment: str
    plan: str
    generator_model: str | None = None


class ProcessResult(BaseModel):
    """Response for POST /api/process — composition of existing dataclasses,
    not a new shape: TranscriptionResult.text + CorrectionResult + SOAPNote."""

    transcript_id: str
    raw_transcript: str
    corrected_transcript: str
    corrections: list[AppliedCorrectionOut] = []
    review_flags: list[ReviewFlagOut] = []
    audit_log: list[CandidateAuditOut] = []
    structured_output: ClinicalStructureOut
    soap_note: SoapNoteOut
    timings: dict[str, float]


class AuditSummaryOut(BaseModel):
    total_candidates: int
    corrected_count: int
    flagged_count: int
    review_required_count: int
    identity_protected_count: int
    ignored_count: int
    alias_matched_count: int


class CorrectionRecordOut(BaseModel):
    original_term: str
    corrected_term: str
    similarity: float


class ReviewRequiredItemOut(BaseModel):
    raw_term: str
    suggested_term: str | None = None
    similarity: float | None = None
    reason: str


class ReviewPackageOut(BaseModel):
    case_id: str
    raw_transcript: str
    corrected_transcript: str
    corrections: list[CorrectionRecordOut] = []
    structured_output: dict = {}
    soap_note: dict = {}
    review_required_items: list[ReviewRequiredItemOut] = []
    audit_summary: AuditSummaryOut | None = None
    priority_flags: list[str] = []
    priority_score: int = 0
    created_at: str = ""
    candidate_audit_log: list[dict] = []


class ReviewPackageSummaryOut(BaseModel):
    """Lightweight listing shape for GET /api/review-packages — full
    transcripts/structures omitted, fetch the detail route for those."""

    case_id: str
    priority_score: int
    priority_flags: list[str] = []
    audit_summary: AuditSummaryOut | None = None
    created_at: str = ""


class DemoCaseItemResultOut(BaseModel):
    section: str
    name: str
    outcome: str


class DemoCaseOut(BaseModel):
    """Mirrors one entry of eval_data/corpus_pipeline_results.json verbatim —
    that file is already the output of the real pipeline run against the
    25-case benchmark corpus, so this is a read-through, not new data."""

    case_id: str
    category: str
    difficulty: str
    raw_transcript: str | None = None
    corrected_transcript: str | None = None
    structured_output: dict | None = None
    soap_note: dict | None = None
    item_results: list[DemoCaseItemResultOut] = []
    error: str | None = None
