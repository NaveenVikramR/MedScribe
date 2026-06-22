import { createContext, useContext, useMemo, useState, type ReactNode } from "react";
import type { ProcessResult } from "../api/types";

interface ActiveCaseContextValue {
  result: ProcessResult | null;
  setResult: (result: ProcessResult | null) => void;
}

const ActiveCaseContext = createContext<ActiveCaseContextValue | null>(null);

export function ActiveCaseProvider({ children }: { children: ReactNode }) {
  const [result, setResult] = useState<ProcessResult | null>(null);

  const value = useMemo(() => ({ result, setResult }), [result]);

  return <ActiveCaseContext.Provider value={value}>{children}</ActiveCaseContext.Provider>;
}

export function useActiveCase(): ActiveCaseContextValue {
  const ctx = useContext(ActiveCaseContext);
  if (!ctx) {
    throw new Error("useActiveCase must be used within ActiveCaseProvider");
  }
  return ctx;
}
