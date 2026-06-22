import { Fragment, useState } from "react";
import type { AuditLogEntry } from "../../api/types";
import { StagePill } from "../shared/StagePill";
import { SimilarityBadge } from "../shared/SimilarityBadge";
import { FaultTreeExplainer } from "./FaultTreeExplainer";

export function CandidateAuditTable({ entries }: { entries: AuditLogEntry[] }) {
  const [expanded, setExpanded] = useState<number | null>(null);

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[640px] text-sm">
        <thead>
          <tr className="border-b border-slate-200 text-left text-xs uppercase tracking-wide text-slate-400">
            <th className="py-2 pr-4">Raw term</th>
            <th className="py-2 pr-4">Action</th>
            <th className="py-2 pr-4">Matched term</th>
            <th className="py-2 pr-4">Similarity</th>
            <th className="py-2 pr-4">Top1 / Top2</th>
            <th className="py-2">Margin</th>
          </tr>
        </thead>
        <tbody>
          {entries.map((entry, i) => (
            <Fragment key={i}>
              <tr
                onClick={() => setExpanded(expanded === i ? null : i)}
                className="cursor-pointer border-b border-slate-100 last:border-0 hover:bg-slate-50"
              >
                <td className="py-2 pr-4 text-slate-700">{entry.raw_term}</td>
                <td className="py-2 pr-4">
                  <StagePill action={entry.action} />
                </td>
                <td className="py-2 pr-4 text-slate-500">{entry.matched_term ?? "—"}</td>
                <td className="py-2 pr-4">
                  <SimilarityBadge score={entry.similarity} />
                </td>
                <td className="py-2 pr-4 font-mono text-xs text-slate-500">
                  {entry.top1_score?.toFixed(3) ?? "—"} / {entry.top2_score?.toFixed(3) ?? "—"}
                </td>
                <td className="py-2 font-mono text-xs text-slate-500">
                  {entry.margin !== null ? entry.margin.toFixed(3) : "—"}
                </td>
              </tr>
              {expanded === i && (
                <tr className="border-b border-slate-100 last:border-0 bg-slate-50">
                  <td colSpan={6} className="px-4 py-2">
                    <FaultTreeExplainer entry={entry} />
                  </td>
                </tr>
              )}
            </Fragment>
          ))}
        </tbody>
      </table>
    </div>
  );
}
