import { useRef, useState, type DragEvent } from "react";

const ACCEPTED_EXTENSIONS = [".wav", ".mp3", ".m4a"];

interface AudioDropzoneProps {
  selectedFile: File | null;
  onFileSelect: (file: File) => void;
  disabled?: boolean;
}

function isAcceptedFile(file: File): boolean {
  const name = file.name.toLowerCase();
  return ACCEPTED_EXTENSIONS.some((ext) => name.endsWith(ext));
}

export function AudioDropzone({ selectedFile, onFileSelect, disabled }: AudioDropzoneProps) {
  const [isDragOver, setIsDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file && isAcceptedFile(file)) {
      onFileSelect(file);
    }
  }

  return (
    <div
      onClick={() => !disabled && inputRef.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setIsDragOver(true);
      }}
      onDragLeave={() => setIsDragOver(false)}
      onDrop={disabled ? undefined : handleDrop}
      className={`rounded-lg border-2 border-dashed px-6 py-12 text-center cursor-pointer transition-colors ${
        disabled
          ? "border-slate-200 bg-slate-50 cursor-not-allowed"
          : isDragOver
            ? "border-slate-900 bg-slate-50"
            : "border-slate-300 hover:border-slate-400"
      }`}
    >
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED_EXTENSIONS.join(",")}
        className="hidden"
        disabled={disabled}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onFileSelect(file);
        }}
      />
      {selectedFile ? (
        <div>
          <p className="text-sm font-medium text-slate-900">{selectedFile.name}</p>
          <p className="mt-1 text-xs text-slate-400">
            {(selectedFile.size / 1024 / 1024).toFixed(2)} MB — click to choose a different file
          </p>
        </div>
      ) : (
        <div>
          <p className="text-sm font-medium text-slate-700">Drop audio here, or click to browse</p>
          <p className="mt-1 text-xs text-slate-400">Accepts .wav, .mp3, .m4a</p>
        </div>
      )}
    </div>
  );
}
