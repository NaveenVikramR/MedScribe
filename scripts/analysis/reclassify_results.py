"""
Re-applies the current attribute_item() classification logic to already-
fetched case data in corpus_pipeline_results.json, without re-running
Whisper/Groq. Needed after fixing the in_soap bidirectional-matching bug
in run_corpus_pipeline_analysis.py post-hoc.
"""
import json
from pathlib import Path

from run_corpus_pipeline_analysis import attribute_item

SELECTED_PATH = Path("eval_data/corpus_audio/selected_cases.json")
RESULTS_PATH = Path("eval_data/corpus_pipeline_results.json")


def main() -> None:
    selected = {c["case_id"]: c for c in json.loads(SELECTED_PATH.read_text(encoding="utf-8"))}
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    for r in results:
        if "error" in r:
            continue
        case = selected.get(r["case_id"])
        if case is None:
            continue

        structure = r["structured_output"]
        note = r["soap_note"]
        soap_text = " ".join([note.get("subjective", ""), note.get("objective", ""),
                               note.get("assessment", ""), note.get("plan", "")])
        med_names = [m["name"] for m in structure.get("medications", [])]
        cond_names = [c["name"] for c in structure.get("conditions", [])]
        allergy_names = [a["allergen"] for a in structure.get("allergies", [])]

        item_results = []
        for med in case["expected_medications"]:
            outcome = attribute_item(med["name"], r["raw_transcript"], r["corrected_transcript"], med_names, soap_text)
            item_results.append({"section": "medications", "name": med["name"], "outcome": outcome})
        for cond in case["expected_conditions"]:
            outcome = attribute_item(cond, r["raw_transcript"], r["corrected_transcript"], cond_names, soap_text)
            item_results.append({"section": "conditions", "name": cond, "outcome": outcome})
        for allergy in case["expected_allergies"]:
            outcome = attribute_item(allergy["allergen"], r["raw_transcript"], r["corrected_transcript"], allergy_names, soap_text)
            item_results.append({"section": "allergies", "name": allergy["allergen"], "outcome": outcome})

        r["item_results"] = item_results

    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Reclassified {len(results)} case(s) -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
