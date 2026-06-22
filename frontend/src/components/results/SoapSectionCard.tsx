export function SoapSectionCard({ label, text }: { label: string; text: string }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4">
      <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">{label}</h3>
      <p className="mt-1.5 text-sm text-slate-700 leading-relaxed">{text}</p>
    </div>
  );
}
