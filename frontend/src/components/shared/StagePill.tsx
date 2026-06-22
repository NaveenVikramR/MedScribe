// `action` covers two distinct vocabularies that both end up here:
// CandidateAudit.action ("corrected" | "flagged" | "ignored" |
// "identity_protected" | "review_required") and the demo corpus's
// item_results outcome strings (e.g. "whisper_ok_then_soap_ok",
// "correction_failed", "...generation_failed") — exact match first,
// substring fallback second so both render with a meaningful tone.
const EXACT_TONES: Record<string, string> = {
  corrected: "bg-emerald-50 text-emerald-700 border-emerald-200",
  flagged: "bg-amber-50 text-amber-700 border-amber-200",
  review_required: "bg-amber-50 text-amber-700 border-amber-200",
  identity_protected: "bg-slate-100 text-slate-600 border-slate-200",
  ignored: "bg-slate-100 text-slate-500 border-slate-200",
};

function resolveTone(action: string): string {
  if (EXACT_TONES[action]) return EXACT_TONES[action];
  if (action.endsWith("_soap_ok")) return "bg-emerald-50 text-emerald-700 border-emerald-200";
  if (action.endsWith("_failed")) return "bg-red-50 text-red-700 border-red-200";
  return "bg-slate-100 text-slate-600 border-slate-200";
}

export function StagePill({ action }: { action: string }) {
  return (
    <span className={`inline-flex items-center rounded-full border px-2 py-0.5 text-xs font-medium ${resolveTone(action)}`}>
      {action.replace(/_/g, " ")}
    </span>
  );
}
