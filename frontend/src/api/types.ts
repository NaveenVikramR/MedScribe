// TypeScript mirrors of backend/api/schemas.py — keep these in sync by hand;
// there are only ~10 small shapes and no codegen step in this project.

export interface AppliedCorrection {
  original_term: string;
  corrected_term: string;
  category: string;
  similarity: number;
  term_id: string;
}

export interface ReviewFlag {
  original_term: string;
  suggested_term: string;
  category: string;
  similarity: number;
  reason: string;
}

export interface CandidateAudit {
  raw_term: string;
  action: string;
  similarity: number;
  matched_term: string | null;
  category: string | null;
  normalized_term: string | null;
  confidence: number | null;
  matched_via: string | null;
  top1_term: string | null;
  top1_score: number | null;
  top2_term: string | null;
  top2_score: number | null;
  margin: number | null;
  identity_protected: boolean;
  review_required: boolean;
  model: string | null;
}

export interface MedicationItem {
  name: string;
  dosage: string | null;
  frequency: string | null;
  route: string | null;
}

export interface ConditionItem {
  name: string;
  status: string;
}

export interface ProcedureItem {
  name: string;
  timing: string | null;
  status: string;
}

export interface SymptomItem {
  name: string;
  duration: string | null;
  severity: string | null;
}

export interface AllergyItem {
  allergen: string;
  reaction: string | null;
}

export interface VitalItem {
  name: string;
  value: string;
  unit: string | null;
}

export interface AssessmentItem {
  text: string;
}

export interface PlanItem {
  text: string;
}

export interface ClinicalStructure {
  medications: MedicationItem[];
  conditions: ConditionItem[];
  procedures: ProcedureItem[];
  symptoms: SymptomItem[];
  allergies: AllergyItem[];
  vitals: VitalItem[];
  assessment_items: AssessmentItem[];
  plan_items: PlanItem[];
  model: string | null;
}

export interface SoapNote {
  subjective: string;
  objective: string;
  assessment: string;
  plan: string;
  generator_model: string | null;
}

export interface ProcessResult {
  transcript_id: string;
  raw_transcript: string;
  corrected_transcript: string;
  corrections: AppliedCorrection[];
  review_flags: ReviewFlag[];
  audit_log: CandidateAudit[];
  structured_output: ClinicalStructure;
  soap_note: SoapNote;
  timings: Record<string, number>;
}

export interface AuditSummary {
  total_candidates: number;
  corrected_count: number;
  flagged_count: number;
  review_required_count: number;
  identity_protected_count: number;
  ignored_count: number;
  alias_matched_count: number;
}

export interface CorrectionRecord {
  original_term: string;
  corrected_term: string;
  similarity: number;
}

export interface ReviewRequiredItem {
  raw_term: string;
  suggested_term: string | null;
  similarity: number | null;
  reason: string;
}

export interface AuditLogEntry {
  raw_term: string;
  action: string;
  normalized_term: string | null;
  matched_term: string | null;
  matched_via: string | null;
  similarity: number | null;
  margin: number | null;
  top1_score: number | null;
  top2_score: number | null;
  model: string | null;
  identity_protected: boolean;
  review_required: boolean;
}

export interface ReviewPackage {
  case_id: string;
  raw_transcript: string;
  corrected_transcript: string;
  corrections: CorrectionRecord[];
  structured_output: Record<string, unknown>;
  soap_note: Record<string, unknown>;
  review_required_items: ReviewRequiredItem[];
  audit_summary: AuditSummary | null;
  priority_flags: string[];
  priority_score: number;
  created_at: string;
  candidate_audit_log: AuditLogEntry[];
}

export interface ReviewPackageSummary {
  case_id: string;
  priority_score: number;
  priority_flags: string[];
  audit_summary: AuditSummary | null;
  created_at: string;
}

export interface DemoCaseItemResult {
  section: string;
  name: string;
  outcome: string;
}

export interface DemoCase {
  case_id: string;
  category: string;
  difficulty: string;
  raw_transcript: string | null;
  corrected_transcript: string | null;
  structured_output: Record<string, unknown> | null;
  soap_note: Record<string, unknown> | null;
  item_results: DemoCaseItemResult[];
  error: string | null;
}
