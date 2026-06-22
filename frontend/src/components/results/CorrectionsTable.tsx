import type { AppliedCorrection } from "../../api/types";
import { SimilarityBadge } from "../shared/SimilarityBadge";
import { EmptyState } from "../shared/EmptyState";

export function CorrectionsTable({ corrections }: { corrections: AppliedCorrection[] }) {
  if (corrections.length === 0) {
    return <EmptyState title="No corrections applied" description="Every term matched the dictionary as-is." />;
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[480px] text-sm">
        <thead>
          <tr className="border-b border-slate-200 text-left text-xs uppercase tracking-wide text-slate-400">
            <th className="py-2 pr-4">Original</th>
            <th className="py-2 pr-4">Corrected</th>
            <th className="py-2 pr-4">Category</th>
            <th className="py-2">Similarity</th>
          </tr>
        </thead>
        <tbody>
          {corrections.map((c, i) => (
            <tr key={i} className="border-b border-slate-100 last:border-0">
              <td className="py-2 pr-4 text-slate-500">{c.original_term}</td>
              <td className="py-2 pr-4 font-medium text-slate-900">{c.corrected_term}</td>
              <td className="py-2 pr-4 text-slate-500">{c.category}</td>
              <td className="py-2">
                <SimilarityBadge score={c.similarity} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
