import type { DemoCase } from "../../api/types";

function deriveOutcome(demoCase: DemoCase): { label: string; tone: string } {
  if (demoCase.error) {
    return { label: "errored", tone: "bg-red-50 text-red-700 border-red-200" };
  }
  const total = demoCase.item_results.length;
  if (total === 0) {
    return { label: "no items tracked", tone: "bg-slate-100 text-slate-500 border-slate-200" };
  }
  const successCount = demoCase.item_results.filter((r) => r.outcome.endsWith("_soap_ok")).length;
  if (successCount === total) {
    return { label: "success", tone: "bg-emerald-50 text-emerald-700 border-emerald-200" };
  }
  if (successCount === 0) {
    return { label: "failed", tone: "bg-red-50 text-red-700 border-red-200" };
  }
  return { label: `partial (${successCount}/${total})`, tone: "bg-amber-50 text-amber-700 border-amber-200" };
}

export function DemoCaseGrid({
  cases,
  selectedCaseId,
  onSelect,
}: {
  cases: DemoCase[];
  selectedCaseId: string | null;
  onSelect: (caseId: string) => void;
}) {
  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
      {cases.map((demoCase) => {
        const outcome = deriveOutcome(demoCase);
        const isSelected = demoCase.case_id === selectedCaseId;
        return (
          <button
            key={demoCase.case_id}
            onClick={() => onSelect(demoCase.case_id)}
            className={`text-left rounded-lg border bg-white p-4 transition-colors hover:border-slate-400 ${
              isSelected ? "border-slate-900 ring-1 ring-slate-900" : "border-slate-200"
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-500">
                {demoCase.category} · {demoCase.difficulty}
              </span>
              <span className={`rounded-full border px-2 py-0.5 text-xs font-medium ${outcome.tone}`}>
                {outcome.label}
              </span>
            </div>
            <p className="mt-2 text-sm text-slate-700 line-clamp-2">
              {demoCase.corrected_transcript?.slice(0, 140) ?? "No transcript available"}
            </p>
            <p className="mt-2 font-mono text-xs text-slate-400">{demoCase.case_id}</p>
          </button>
        );
      })}
    </div>
  );
}
