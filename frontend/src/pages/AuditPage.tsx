import { useParams } from "react-router-dom";
import { useReviewPackage } from "../hooks/useReviewPackages";
import { Spinner } from "../components/shared/Spinner";
import { ErrorBanner } from "../components/shared/ErrorBanner";
import { EmptyState } from "../components/shared/EmptyState";
import { AuditSummaryCard } from "../components/audit/AuditSummaryCard";
import { PriorityFlagsBanner } from "../components/audit/PriorityFlagsBanner";
import { CandidateAuditTable } from "../components/audit/CandidateAuditTable";

export function AuditPage() {
  const { caseId } = useParams<{ caseId: string }>();
  const { data: pkg, isLoading, error } = useReviewPackage(caseId);

  if (isLoading) {
    return (
      <div className="flex items-center gap-2 text-sm text-slate-500">
        <Spinner className="h-4 w-4" /> Loading audit trail…
      </div>
    );
  }

  if (error) {
    return <ErrorBanner message={error.message} />;
  }

  if (!pkg) {
    return <EmptyState title="No audit data found" description={`No review package exists for ${caseId}.`} />;
  }

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold text-slate-900 font-mono">{pkg.case_id}</h1>

      {pkg.audit_summary && <AuditSummaryCard summary={pkg.audit_summary} />}

      <PriorityFlagsBanner flags={pkg.priority_flags} score={pkg.priority_score} />

      <div className="rounded-lg border border-slate-200 bg-white p-4">
        <h2 className="mb-2 text-sm font-medium text-slate-700">Candidate audit log</h2>
        {pkg.candidate_audit_log.length > 0 ? (
          <CandidateAuditTable entries={pkg.candidate_audit_log} />
        ) : (
          <EmptyState title="No candidates recorded" />
        )}
      </div>
    </div>
  );
}
