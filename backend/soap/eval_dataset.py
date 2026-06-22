"""
Ground truth dataset model + loader for SOAP structuring/generation evaluation.

Mirrors backend.evaluation.dataset's pattern. Note: this is a SEPARATE,
small, hand-curated eval set — it does not inherit the correction engine's
eval set, and inherits the identical "too small to be statistically
meaningful yet" caveat already established for that one.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SoapExpectedItem:
    section: str  # "medications" | "conditions" | "procedures" | "symptoms" |
                  # "allergies" | "vitals" | "assessment_items" | "plan_items"
    value: str


@dataclass
class SoapEvalCase:
    case_id: str
    corrected_transcript: str
    expected_items: list[SoapExpectedItem] = field(default_factory=list)
    notes: str = ""


def load_soap_eval_cases(path: Path) -> list[SoapEvalCase]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    cases = []
    for c in raw["cases"]:
        items = [SoapExpectedItem(**i) for i in c.get("expected_items", [])]
        cases.append(
            SoapEvalCase(
                case_id=c["case_id"],
                corrected_transcript=c["corrected_transcript"],
                expected_items=items,
                notes=c.get("notes", ""),
            )
        )
    return cases
