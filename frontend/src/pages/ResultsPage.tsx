import { useParams } from "react-router-dom";
import { useActiveCase } from "../context/ActiveCaseContext";
import { EmptyState } from "../components/shared/EmptyState";
import { CaseHeader } from "../components/results/CaseHeader";
import { ResultsTabs, useResultsTab } from "../components/results/ResultsTabs";
import { TranscriptDiffView } from "../components/results/TranscriptDiffView";
import { CorrectionsTable } from "../components/results/CorrectionsTable";
import { ReviewFlagsList } from "../components/results/ReviewFlagsList";
import { SoapSectionCard } from "../components/results/SoapSectionCard";
import { ClinicalStructurePanel } from "../components/results/ClinicalStructurePanel";

export function ResultsPage() {
  const { caseId } = useParams<{ caseId: string }>();
  const { result } = useActiveCase();
  const [activeTab, setActiveTab] = useResultsTab();

  if (!result || result.transcript_id !== caseId) {
    return (
      <EmptyState
        title="No data for this case in memory"
        description="Results are only held for the case you just processed. Upload a new file to see results."
      />
    );
  }

  return (
    <div>
      <CaseHeader result={result} />

      <div className="mt-6">
        <ResultsTabs activeTab={activeTab} onTabChange={setActiveTab}>
          {activeTab === "Transcript" && (
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <TranscriptDiffView
                rawTranscript={result.raw_transcript}
                correctedTranscript={result.corrected_transcript}
                corrections={result.corrections}
              />
            </div>
          )}

          {activeTab === "Corrections" && (
            <div className="space-y-4">
              <div className="rounded-lg border border-slate-200 bg-white p-4">
                <CorrectionsTable corrections={result.corrections} />
              </div>
              <ReviewFlagsList flags={result.review_flags} />
            </div>
          )}

          {activeTab === "SOAP Note" && (
            <div className="space-y-3">
              <SoapSectionCard label="Subjective" text={result.soap_note.subjective} />
              <SoapSectionCard label="Objective" text={result.soap_note.objective} />
              <SoapSectionCard label="Assessment" text={result.soap_note.assessment} />
              <SoapSectionCard label="Plan" text={result.soap_note.plan} />
              <ClinicalStructurePanel structure={result.structured_output} />
            </div>
          )}
        </ResultsTabs>
      </div>
    </div>
  );
}
