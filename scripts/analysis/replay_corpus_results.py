"""
Reconstructs corpus pipeline results from already-logged audit data instead
of re-running Whisper/Groq — the first run's actual pipeline execution
succeeded for 24/25 cases; only the post-hoc comparison script had a bug
(MedicationItem subscript error), which crashed AFTER both audit logs had
already been written. Re-running real API calls to fix a comparison bug
would be wasteful; this reuses backend.validation.package_builder's
reconstruction approach instead.
"""

import json
from pathlib import Path

from backend.correction.engine import apply_corrections
from backend.correction.models import AppliedCorrection
from backend.extraction.audit_log import DEFAULT_DB_PATH as CORRECTION_DB, fetch_all as fetch_correction_rows
from backend.soap.audit_log import DEFAULT_DB_PATH as SOAP_DB, fetch_soap_entry

SELECTED_PATH = Path("eval_data/corpus_audio/selected_cases.json")
RESULTS_PATH = Path("eval_data/corpus_pipeline_results.json")


def contains(haystack: str, needle: str) -> bool:
    return needle.strip().lower() in haystack.lower()


def fuzzy_match(a: str, b: str) -> bool:
    """Bidirectional substring match: catches legitimate canonicalization
    (e.g. ground truth 'Seasonal Allergic Rhinitis' vs canonicalized
    'Allergic Rhinitis') that one-directional `needle in haystack` misses
    when the canonical form is a strict substring of the ground-truth label."""
    a, b = a.strip().lower(), b.strip().lower()
    return a in b or b in a


def attribute_item(name: str, raw: str, corrected: str, structure_names: list[str], soap_text: str) -> str:
    in_raw = contains(raw, name)
    in_structure = any(fuzzy_match(sn, name) for sn in structure_names)
    # Structure-level evidence (a downstream stage) corroborates that
    # correction succeeded even if the corrected transcript text no longer
    # contains the ground truth's exact (possibly pre-canonicalization) wording.
    in_corrected = contains(corrected, name) or in_structure
    canonical_forms = [sn for sn in structure_names if fuzzy_match(sn, name)] + [name]
    in_soap = any(contains(soap_text, form) for form in canonical_forms)

    if not in_corrected:
        return "correction_failed" if not in_raw else "whisper_ok_correction_dropped_it"
    base = "corrected" if not in_raw else "whisper_ok"
    if not in_structure:
        return f"{base}_then_structuring_failed"
    if not in_soap:
        return f"{base}_then_generation_failed"
    return f"{base}_then_soap_ok"


def main() -> None:
    selected = json.loads(SELECTED_PATH.read_text(encoding="utf-8"))
    all_correction_rows = fetch_correction_rows(CORRECTION_DB)
    results = []

    for case in selected:
        case_id = case["case_id"]
        case_rows = [r for r in all_correction_rows if r["transcript_id"] == case_id]

        if not case_rows:
            results.append({"case_id": case_id, "category": case["category"],
                             "difficulty": case["difficulty"], "error": "no correction audit rows found"})
            continue

        raw_transcript = next((r["transcript_text"] for r in case_rows if r["transcript_text"]), "")
        corrections = [
            AppliedCorrection(original_term=r["raw_term"], corrected_term=r["retrieved_candidate"],
                               category="", similarity=r["score"] or 0.0, term_id="")
            for r in case_rows if r["action"] == "corrected" and r["retrieved_candidate"]
        ]
        corrected_transcript = apply_corrections(raw_transcript, corrections)

        soap_entry = fetch_soap_entry(case_id, SOAP_DB)
        if soap_entry is None:
            results.append({"case_id": case_id, "category": case["category"], "difficulty": case["difficulty"],
                             "raw_transcript": raw_transcript, "corrected_transcript": corrected_transcript,
                             "error": "no SOAP audit entry found — structuring/generation failed before logging"})
            continue

        structure = soap_entry["structured_output"]
        note = soap_entry["soap_note"]
        soap_text = " ".join([note.get("subjective", ""), note.get("objective", ""),
                               note.get("assessment", ""), note.get("plan", "")])

        med_names = [m["name"] for m in structure.get("medications", [])]
        cond_names = [c["name"] for c in structure.get("conditions", [])]
        allergy_names = [a["allergen"] for a in structure.get("allergies", [])]

        item_results = []
        for med in case["expected_medications"]:
            outcome = attribute_item(med["name"], raw_transcript, corrected_transcript, med_names, soap_text)
            item_results.append({"section": "medications", "name": med["name"], "outcome": outcome})
        for cond in case["expected_conditions"]:
            outcome = attribute_item(cond, raw_transcript, corrected_transcript, cond_names, soap_text)
            item_results.append({"section": "conditions", "name": cond, "outcome": outcome})
        for allergy in case["expected_allergies"]:
            outcome = attribute_item(allergy["allergen"], raw_transcript, corrected_transcript, allergy_names, soap_text)
            item_results.append({"section": "allergies", "name": allergy["allergen"], "outcome": outcome})

        results.append({
            "case_id": case_id, "category": case["category"], "difficulty": case["difficulty"],
            "raw_transcript": raw_transcript, "corrected_transcript": corrected_transcript,
            "structured_output": structure, "soap_note": note, "item_results": item_results,
        })
        print(f"{case_id}: {len(item_results)} items tracked")

    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(results)} case results -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
