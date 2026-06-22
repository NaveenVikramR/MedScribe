// Thresholds match backend.correction.models.CorrectionConfig defaults
// (auto_correct_threshold=0.90, review_threshold=0.80), not arbitrary cutoffs.
export function SimilarityBadge({ score }: { score: number | null }) {
  if (score === null) {
    return <span className="text-xs text-slate-400">—</span>;
  }

  const tone =
    score >= 0.9
      ? "bg-emerald-50 text-emerald-700 border-emerald-200"
      : score >= 0.8
        ? "bg-amber-50 text-amber-700 border-amber-200"
        : "bg-red-50 text-red-700 border-red-200";

  return (
    <span className={`inline-flex items-center rounded-full border px-2 py-0.5 text-xs font-mono ${tone}`}>
      {score.toFixed(3)}
    </span>
  );
}
