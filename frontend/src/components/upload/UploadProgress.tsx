import { Spinner } from "../shared/Spinner";

// The backend runs transcription -> correction -> SOAP generation as one
// synchronous request (see docs/FRONTEND_ARCHITECTURE.md §1.2) — there's no
// per-stage progress event to listen for, so all three stages are shown as
// "in progress" together rather than faking incremental completion.
const STAGES = ["Transcribing audio", "Correcting medical terms", "Generating SOAP note"];

export function UploadProgress() {
  return (
    <div className="rounded-lg border border-slate-200 bg-white px-6 py-8">
      <div className="flex items-center gap-3 mb-4">
        <Spinner className="h-4 w-4" />
        <p className="text-sm font-medium text-slate-700">Processing audio…</p>
      </div>
      <ul className="space-y-2">
        {STAGES.map((stage) => (
          <li key={stage} className="flex items-center gap-2 text-sm text-slate-500">
            <span className="h-1.5 w-1.5 rounded-full bg-slate-300" />
            {stage}
          </li>
        ))}
      </ul>
      <p className="mt-4 text-xs text-slate-400">
        This can take 10–30 seconds depending on clip length.
      </p>
    </div>
  );
}
