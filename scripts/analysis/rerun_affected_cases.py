"""
Re-runs the live pipeline (Whisper local + Groq API) on only the cases
affected by this round's fixes (SOAP completeness patch, NSAID/Fluticasone/
Sitagliptin/brand-alias dictionary patches), instead of the full 25-case
corpus, to keep API cost down. Merges results back into
eval_data/corpus_pipeline_results.json by case_id, leaving unaffected cases
untouched.
"""
import json
from pathlib import Path

from run_corpus_pipeline_analysis import process_case

SELECTED_PATH = Path("eval_data/corpus_audio/selected_cases.json")
RESULTS_PATH = Path("eval_data/corpus_pipeline_results.json")

AFFECTED_CASE_IDS = {
    "diabetes_followup_hard_002",   # Sitagliptin, Lisinopril (threshold)
    "elderly_polypharmacy_hard_002",  # Lisinopril, Sitagliptin (threshold)
    "respiratory_hard_002",         # Fluticasone (dictionary fix) + generation_failed items
    "respiratory_easy_004",         # NSAIDs (dictionary fix)
    "medication_change_easy_001",   # Amlodipine, NSAIDs (dictionary fix)
    "allergy_discussion_hard_001",  # Cetirizine + generation_failed
    "allergy_discussion_easy_004",  # Codeine + generation_failed
    "cardiology_easy_002",          # Rosuvastatin generation_failed
    "medication_refill_hard_004",   # Type 2 Diabetes Mellitus generation_failed
    "family_history_heavy_easy_001",  # Hypertension generation_failed
    "asr_stress_001",               # Prozac (brand alias)
    "asr_stress_005",               # Klonopin
    "asr_stress_009",               # Inderal (brand alias)
    "asr_stress_013",               # hydralazine
    "asr_stress_017",               # Zyrtec (brand alias)
}


def main() -> None:
    selected = json.loads(SELECTED_PATH.read_text(encoding="utf-8"))
    existing = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    by_id = {r["case_id"]: r for r in existing}

    targets = [c for c in selected if c["case_id"] in AFFECTED_CASE_IDS]
    print(f"Re-running {len(targets)} affected case(s) out of {len(selected)} total.\n")

    for case in targets:
        try:
            result = process_case(case)
        except Exception as exc:
            print(f"  ERROR processing {case['case_id']}: {exc}")
            result = {"case_id": case["case_id"], "category": case["category"],
                      "difficulty": case["difficulty"], "error": str(exc)}
        by_id[result["case_id"]] = result
        RESULTS_PATH.write_text(
            json.dumps(list(by_id.values()), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(f"\nMerged results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
