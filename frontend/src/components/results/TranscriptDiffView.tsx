import type { ReactNode } from "react";
import type { AppliedCorrection } from "../../api/types";

interface Interval {
  start: number;
  end: number;
  correction: AppliedCorrection;
}

function findHighlightIntervals(text: string, corrections: AppliedCorrection[]): Interval[] {
  const lowerText = text.toLowerCase();
  const intervals: Interval[] = [];

  for (const correction of corrections) {
    const needle = correction.corrected_term.toLowerCase();
    if (!needle) continue;
    let fromIndex = 0;
    while (true) {
      const idx = lowerText.indexOf(needle, fromIndex);
      if (idx === -1) break;
      intervals.push({ start: idx, end: idx + needle.length, correction });
      fromIndex = idx + needle.length;
    }
  }

  intervals.sort((a, b) => a.start - b.start);

  // Drop overlaps — keep the earliest-starting interval when two collide.
  const resolved: Interval[] = [];
  let lastEnd = -1;
  for (const interval of intervals) {
    if (interval.start >= lastEnd) {
      resolved.push(interval);
      lastEnd = interval.end;
    }
  }
  return resolved;
}

function HighlightedText({ text, corrections }: { text: string; corrections: AppliedCorrection[] }) {
  const intervals = findHighlightIntervals(text, corrections);
  if (intervals.length === 0) {
    return <>{text}</>;
  }

  const nodes: ReactNode[] = [];
  let cursor = 0;
  intervals.forEach((interval, i) => {
    if (interval.start > cursor) {
      nodes.push(text.slice(cursor, interval.start));
    }
    nodes.push(
      <mark
        key={i}
        title={`was: "${interval.correction.original_term}" (similarity ${interval.correction.similarity.toFixed(3)})`}
        className="rounded bg-amber-100 px-0.5 text-amber-900 cursor-help"
      >
        {text.slice(interval.start, interval.end)}
      </mark>,
    );
    cursor = interval.end;
  });
  if (cursor < text.length) {
    nodes.push(text.slice(cursor));
  }
  return <>{nodes}</>;
}

export function TranscriptDiffView({
  rawTranscript,
  correctedTranscript,
  corrections,
}: {
  rawTranscript: string;
  correctedTranscript: string;
  corrections: AppliedCorrection[];
}) {
  return (
    <div className="space-y-4">
      <div>
        <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Raw transcript</h3>
        <p className="mt-1 text-sm text-slate-500 whitespace-pre-wrap">{rawTranscript}</p>
      </div>
      <div>
        <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Corrected transcript</h3>
        <p className="mt-1 text-sm text-slate-800 whitespace-pre-wrap">
          <HighlightedText text={correctedTranscript} corrections={corrections} />
        </p>
      </div>
      {corrections.length > 0 && (
        <p className="text-xs text-slate-400">
          Highlighted terms were auto-corrected — hover to see the original wording and similarity score.
        </p>
      )}
    </div>
  );
}
