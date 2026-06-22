import { useState, type ReactNode } from "react";

const TABS = ["Transcript", "Corrections", "SOAP Note"] as const;
export type ResultsTab = (typeof TABS)[number];

interface ResultsTabsProps {
  activeTab: ResultsTab;
  onTabChange: (tab: ResultsTab) => void;
  children: ReactNode;
}

export function ResultsTabs({ activeTab, onTabChange, children }: ResultsTabsProps) {
  return (
    <div>
      <div className="flex gap-1 border-b border-slate-200">
        {TABS.map((tab) => (
          <button
            key={tab}
            onClick={() => onTabChange(tab)}
            className={`px-4 py-2 text-sm font-medium transition-colors border-b-2 -mb-px ${
              activeTab === tab
                ? "border-slate-900 text-slate-900"
                : "border-transparent text-slate-500 hover:text-slate-700"
            }`}
          >
            {tab}
          </button>
        ))}
      </div>
      <div className="pt-4">{children}</div>
    </div>
  );
}

export function useResultsTab(initial: ResultsTab = "Transcript") {
  return useState<ResultsTab>(initial);
}
