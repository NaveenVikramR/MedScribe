import { useState } from "react";
import type { ClinicalStructure } from "../../api/types";

// Mirrors backend.soap.generator._item_text per-section field extraction —
// same field names, same shape, no new logic.
function describeSection(structure: ClinicalStructure): { label: string; chips: string[] }[] {
  return [
    {
      label: "Medications",
      chips: structure.medications.map((m) =>
        [m.name, m.dosage, m.frequency].filter(Boolean).join(" · "),
      ),
    },
    { label: "Conditions", chips: structure.conditions.map((c) => `${c.name} (${c.status})`) },
    { label: "Procedures", chips: structure.procedures.map((p) => p.name) },
    { label: "Symptoms", chips: structure.symptoms.map((s) => s.name) },
    {
      label: "Allergies",
      chips: structure.allergies.map((a) => (a.reaction ? `${a.allergen} (${a.reaction})` : a.allergen)),
    },
    { label: "Vitals", chips: structure.vitals.map((v) => `${v.name}: ${v.value}${v.unit ?? ""}`) },
    { label: "Assessment items", chips: structure.assessment_items.map((a) => a.text) },
    { label: "Plan items", chips: structure.plan_items.map((p) => p.text) },
  ];
}

export function ClinicalStructurePanel({ structure }: { structure: ClinicalStructure }) {
  const [isOpen, setIsOpen] = useState(false);
  const sections = describeSection(structure).filter((s) => s.chips.length > 0);

  return (
    <div className="rounded-lg border border-slate-200 bg-white">
      <button
        onClick={() => setIsOpen((v) => !v)}
        className="flex w-full items-center justify-between px-4 py-3 text-left text-sm font-medium text-slate-700"
      >
        View structured data ({sections.reduce((n, s) => n + s.chips.length, 0)} items)
        <span className="text-slate-400">{isOpen ? "−" : "+"}</span>
      </button>
      {isOpen && sections.length === 0 && (
        <p className="border-t border-slate-100 px-4 py-3 text-sm text-slate-400">
          No structured items were extracted for this case.
        </p>
      )}
      {isOpen && sections.length > 0 && (
        <div className="space-y-3 border-t border-slate-100 px-4 py-3">
          {sections.map((section) => (
            <div key={section.label}>
              <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                {section.label}
              </h4>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {section.chips.map((chip, i) => (
                  <span
                    key={i}
                    className="rounded-full bg-slate-100 px-2.5 py-1 text-xs text-slate-700"
                  >
                    {chip}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
