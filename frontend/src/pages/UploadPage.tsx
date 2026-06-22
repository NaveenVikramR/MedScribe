import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { AudioDropzone } from "../components/upload/AudioDropzone";
import { UploadProgress } from "../components/upload/UploadProgress";
import { ErrorBanner } from "../components/shared/ErrorBanner";
import { useProcessAudio } from "../hooks/useProcessAudio";
import { useActiveCase } from "../context/ActiveCaseContext";

export function UploadPage() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const { setResult } = useActiveCase();
  const navigate = useNavigate();
  const { mutate, isPending, error } = useProcessAudio();

  function handleSubmit() {
    if (!selectedFile) return;
    mutate(selectedFile, {
      onSuccess: (result) => {
        setResult(result);
        navigate(`/results/${result.transcript_id}`);
      },
    });
  }

  return (
    <div className="max-w-xl mx-auto">
      <h1 className="text-2xl font-semibold text-slate-900">Upload medical audio</h1>
      <p className="mt-1 text-sm text-slate-500">
        Run a recorded consultation through transcription, medical-term correction, and SOAP
        note generation.
      </p>

      <div className="mt-6">
        {isPending ? (
          <UploadProgress />
        ) : (
          <>
            <AudioDropzone selectedFile={selectedFile} onFileSelect={setSelectedFile} />
            <button
              onClick={handleSubmit}
              disabled={!selectedFile}
              className="mt-4 w-full rounded-md bg-slate-900 px-4 py-2.5 text-sm font-medium text-white transition-colors disabled:bg-slate-200 disabled:text-slate-400 hover:bg-slate-700 disabled:hover:bg-slate-200"
            >
              Process audio
            </button>
          </>
        )}

        {error && (
          <div className="mt-4">
            <ErrorBanner message={error.message} />
          </div>
        )}
      </div>
    </div>
  );
}
