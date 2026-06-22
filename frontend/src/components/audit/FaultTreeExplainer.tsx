import type { AuditLogEntry } from "../../api/types";

// Plain-language explanation computed client-side from fields the API
// already returns (action/similarity/margin/matched_via) — not a call into
// backend.evaluation.runner's _diagnose_failure, which needs ground truth
// that doesn't exist for production audit data, only labeled eval sets.
// This is deliberately a simplified heuristic, not the same fault-tree
// categorization the eval suite uses.
function explain(entry: AuditLogEntry): string {
  if (entry.identity_protected) {
    return "Raw term already exactly matched a canonical term or alias — correction was skipped intentionally (identity protection).";
  }
  if (entry.action === "corrected") {
    return `Matched "${entry.matched_term}" via ${entry.matched_via ?? "unknown"} at similarity ${entry.similarity?.toFixed(3)} — above the auto-correct threshold (0.90).`;
  }
  if (entry.action === "flagged" || entry.review_required) {
    if (entry.margin !== null && entry.margin < 0.05) {
      return `Matched "${entry.matched_term}" at similarity ${entry.similarity?.toFixed(3)}, but the gap to the next-best candidate (margin ${entry.margin.toFixed(3)}) was too small to auto-correct confidently — flagged for human review.`;
    }
    return `Matched "${entry.matched_term}" at similarity ${entry.similarity?.toFixed(3)}, in the review band (0.80–0.90) — flagged for human review rather than auto-corrected.`;
  }
  if (entry.action === "ignored") {
    if (!entry.matched_term) {
      return "No dictionary candidate retrieved for this term — likely a coverage gap or an unrecognized/non-medical term.";
    }
    return `Best candidate "${entry.matched_term}" at similarity ${entry.similarity?.toFixed(3)} fell below the minimum confidence threshold (0.70) — left uncorrected.`;
  }
  return "No further explanation available for this action.";
}

export function FaultTreeExplainer({ entry }: { entry: AuditLogEntry }) {
  return <p className="text-xs text-slate-500">{explain(entry)}</p>;
}
