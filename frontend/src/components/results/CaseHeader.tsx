import { Link } from "react-router-dom";
import type { ProcessResult } from "../../api/types";

export function CaseHeader({ result }: { result: ProcessResult }) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-4">
      <div>
        <h1 className="text-xl font-semibold text-slate-900 font-mono break-all">{result.transcript_id}</h1>
        <div className="mt-2 flex flex-wrap gap-2">
          <TimingChip label="transcription" seconds={result.timings.transcription_s} />
          <TimingChip label="correction" seconds={result.timings.correction_s} />
          <TimingChip label="soap" seconds={result.timings.soap_s} />
        </div>
      </div>
      <Link
        to={`/results/${result.transcript_id}/audit`}
        className="shrink-0 text-sm font-medium text-slate-600 underline hover:text-slate-900"
      >
        View audit trail →
      </Link>
    </div>
  );
}

function TimingChip({ label, seconds }: { label: string; seconds: number | undefined }) {
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-1 text-xs text-slate-500">
      {label} <span className="font-mono text-slate-700">{seconds?.toFixed(2) ?? "—"}s</span>
    </span>
  );
}
