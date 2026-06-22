import type { ReviewFlag } from "../../api/types";
import { SimilarityBadge } from "../shared/SimilarityBadge";

export function ReviewFlagsList({ flags }: { flags: ReviewFlag[] }) {
  if (flags.length === 0) return null;

  return (
    <div>
      <h3 className="text-xs font-semibold uppercase tracking-wide text-amber-600">
        Flagged for human review ({flags.length})
      </h3>
      <ul className="mt-2 space-y-2">
        {flags.map((flag, i) => (
          <li
            key={i}
            className="rounded-md border-l-4 border-amber-400 bg-amber-50 px-3 py-2 text-sm"
          >
            <div className="flex items-center justify-between gap-3">
              <span>
                <span className="text-slate-500">{flag.original_term}</span>
                <span className="mx-2 text-slate-400">→?</span>
                <span className="font-medium text-slate-900">{flag.suggested_term}</span>
              </span>
              <SimilarityBadge score={flag.similarity} />
            </div>
            <p className="mt-1 text-xs text-amber-700">{flag.reason}</p>
          </li>
        ))}
      </ul>
    </div>
  );
}
