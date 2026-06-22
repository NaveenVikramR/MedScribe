"""
ARCHIVED — one-time data patch, already applied to the live database/eval data. Not meant to be re-run; kept for provenance. Relative paths assume the old repo-root layout.

One-time data correction (not new data generation) for the confirmed
evaluation artifact: asr_stress_cases' expected_allergies used an
unmatchable compound string "Sulfa drugs or Penicillin (patient uncertain)".

Only the template that asks "Any allergies?" actually mentions allergies in
the transcript (templates without that line have no allergy content at all).
Splits the compound label into the two atomic terms the patient actually
named, and clears expected_allergies for cases whose transcript never raises
the topic.
"""
import json
from pathlib import Path

BAD_LABEL = "Sulfa drugs or Penicillin (patient uncertain)"
TARGETS = [
    Path("eval_data/synthetic_clinical_corpus.json"),
    Path("eval_data/corpus_audio/selected_cases.json"),
]


def fix_case(case: dict) -> bool:
    allergies = case.get("expected_allergies", [])
    if not any(a.get("allergen") == BAD_LABEL for a in allergies):
        return False

    mentions_allergy = "allerg" in case.get("transcript", "").lower()
    if mentions_allergy:
        case["expected_allergies"] = [
            {"allergen": "Sulfa", "reaction": "unspecified"},
            {"allergen": "Penicillin", "reaction": "unspecified"},
        ]
    else:
        case["expected_allergies"] = []
    return True


def main() -> None:
    for path in TARGETS:
        data = json.loads(path.read_text(encoding="utf-8"))
        cases = data if isinstance(data, list) else data.get("asr_stress_cases", [])
        if not cases and isinstance(data, dict):
            # corpus file nests asr_stress_cases under a key; fall back to scanning all known list keys
            for key in ("asr_stress_cases", "main_cases", "cases"):
                if key in data:
                    cases = data[key]
                    break

        fixed = 0
        for case in cases:
            if fix_case(case):
                fixed += 1

        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{path}: fixed {fixed} case(s)")


if __name__ == "__main__":
    main()
