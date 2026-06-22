import type { AuditSummary } from "../../api/types";

const STATS: { key: keyof AuditSummary; label: string }[] = [
  { key: "total_candidates", label: "Total candidates" },
  { key: "corrected_count", label: "Corrected" },
  { key: "flagged_count", label: "Flagged" },
  { key: "review_required_count", label: "Review required" },
  { key: "identity_protected_count", label: "Identity protected" },
  { key: "ignored_count", label: "Ignored" },
  { key: "alias_matched_count", label: "Alias matches" },
];

export function AuditSummaryCard({ summary }: { summary: AuditSummary }) {
  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
      {STATS.map(({ key, label }) => (
        <div key={key} className="rounded-lg border border-slate-200 bg-white px-3 py-2.5">
          <p className="text-xs text-slate-400">{label}</p>
          <p className="mt-0.5 text-lg font-semibold text-slate-900">{summary[key]}</p>
        </div>
      ))}
    </div>
  );
}
