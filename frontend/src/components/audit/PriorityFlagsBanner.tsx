// Labels mirror backend.validation.models.PRIORITY_WEIGHTS keys exactly.
const FLAG_LABELS: Record<string, string> = {
  review_required: "Contains review-required candidate(s)",
  low_margin: "Low top1/top2 similarity margin",
  flagged: "Contains flagged candidate(s)",
  multiple_corrections: "Multiple corrections applied",
  identity_protection: "Identity-protected term(s) present",
};

export function PriorityFlagsBanner({ flags, score }: { flags: string[]; score: number }) {
  if (flags.length === 0) return null;

  return (
    <div className="rounded-md border border-amber-200 bg-amber-50 px-4 py-3">
      <div className="flex items-center justify-between">
        <p className="text-sm font-medium text-amber-800">Priority score: {score}</p>
      </div>
      <ul className="mt-1.5 flex flex-wrap gap-2">
        {flags.map((flag) => (
          <li
            key={flag}
            className="rounded-full border border-amber-300 bg-white px-2.5 py-0.5 text-xs text-amber-700"
          >
            {FLAG_LABELS[flag] ?? flag}
          </li>
        ))}
      </ul>
    </div>
  );
}
