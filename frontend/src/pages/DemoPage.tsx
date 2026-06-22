import { useState } from "react";
import { Link } from "react-router-dom";
import { useDemoCases } from "../hooks/useDemoCases";
import { Spinner } from "../components/shared/Spinner";
import { ErrorBanner } from "../components/shared/ErrorBanner";
import { EmptyState } from "../components/shared/EmptyState";
import { DemoCaseGrid } from "../components/demo/DemoCaseGrid";
import { StagePill } from "../components/shared/StagePill";

export function DemoPage() {
  const { data: cases, isLoading, error } = useDemoCases();
  const [selectedCaseId, setSelectedCaseId] = useState<string | null>(null);

  if (isLoading) {
    return (
      <div className="flex items-center gap-2 text-sm text-slate-500">
        <Spinner className="h-4 w-4" /> Loading demo corpus…
      </div>
    );
  }

  if (error) {
    return <ErrorBanner message={error.message} />;
  }

  if (!cases || cases.length === 0) {
    return <EmptyState title="No demo cases available" />;
  }

  const selected = cases.find((c) => c.case_id === selectedCaseId) ?? null;

  return (
    <div>
      <h1 className="text-xl font-semibold text-slate-900">Demo dataset</h1>
      <p className="mt-1 text-sm text-slate-500">
        {cases.length} pre-baked cases from the synthetic benchmark corpus — select one to inspect
        without uploading audio.
      </p>

      <div className="mt-6">
        <DemoCaseGrid cases={cases} selectedCaseId={selectedCaseId} onSelect={setSelectedCaseId} />
      </div>

      {selected && (
        <div className="mt-6 rounded-lg border border-slate-200 bg-white p-4">
          <div className="flex items-center justify-between">
            <h2 className="font-mono text-sm font-medium text-slate-900">{selected.case_id}</h2>
            <Link
              to={`/results/${selected.case_id}/audit`}
              className="text-sm text-slate-500 underline hover:text-slate-900"
            >
              View audit trail →
            </Link>
          </div>

          {selected.error ? (
            <p className="mt-3 text-sm text-red-600">{selected.error}</p>
          ) : (
            <>
              <div className="mt-3">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Corrected transcript
                </h3>
                <p className="mt-1 text-sm text-slate-600 whitespace-pre-wrap">
                  {selected.corrected_transcript}
                </p>
              </div>

              {selected.soap_note && (
                <div className="mt-4 grid gap-2 sm:grid-cols-2">
                  {(["subjective", "objective", "assessment", "plan"] as const).map((field) => (
                    <div key={field} className="rounded-md bg-slate-50 p-3">
                      <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                        {field}
                      </h4>
                      <p className="mt-1 text-sm text-slate-700">
                        {String(selected.soap_note?.[field] ?? "—")}
                      </p>
                    </div>
                  ))}
                </div>
              )}

              <div className="mt-4">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Item outcomes ({selected.item_results.length})
                </h3>
                <ul className="mt-2 space-y-1.5">
                  {selected.item_results.map((item, i) => (
                    <li key={i} className="flex items-center justify-between text-sm">
                      <span className="text-slate-600">
                        [{item.section}] {item.name}
                      </span>
                      <StagePill action={item.outcome} />
                    </li>
                  ))}
                </ul>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
