"""
Runs the full pipeline (Whisper -> Correction -> SOAP) against the 25
representative corpus cases and produces a stage-by-stage failure analysis:
for each expected medication/condition, was it lost at the Whisper stage,
recovered by Correction, lost at Structuring, or dropped during SOAP
generation?

Attribution logic (per expected item, e.g. one medication name):
  - present in raw Whisper transcript?            -> whisper_ok
  - NOT in raw, but present in corrected_transcript -> corrected (success)
  - NOT in raw, NOT in corrected                    -> correction_failed
  - present in corrected_transcript but NOT in ClinicalStructure -> structuring_failed
  - present in ClinicalStructure but NOT mentioned in SOAP note text -> generation_failed

This is the earliest-stage-first attribution principle already used
throughout this project's fault-tree logic, applied to a new ground-truth
shape (the synthetic corpus) rather than duplicating new infrastructure.
"""

import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from dotenv import load_dotenv
load_dotenv()

import json
import logging
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

logging.basicConfig(level=logging.WARNING, format="%(message)s")
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("faster_whisper").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)

from backend.correction.models import CorrectionConfig
from backend.correction.service import correct_transcript
from backend.extraction.audit_log import log_audit_entries
from backend.soap.audit_log import log_soap_output
from backend.soap.service import generate_soap_from_transcript
from backend.transcription.engine import load_model, transcribe

SELECTED_PATH = Path("eval_data/corpus_audio/selected_cases.json")
AUDIO_DIR = Path("eval_data/corpus_audio")
RESULTS_PATH = Path("eval_data/corpus_pipeline_results.json")


def contains(haystack: str, needle: str) -> bool:
    return needle.strip().lower() in haystack.lower()


def fuzzy_match(a: str, b: str) -> bool:
    """Bidirectional substring match — catches legitimate canonicalization
    (e.g. ground truth 'Seasonal Allergic Rhinitis' vs canonicalized
    'Allergic Rhinitis') that one-directional containment misclassifies as
    a regression."""
    a, b = a.strip().lower(), b.strip().lower()
    return bool(a) and bool(b) and (a in b or b in a)


def attribute_item(name: str, raw: str, corrected: str, structure_names: list[str], soap_text: str) -> str:
    in_raw = contains(raw, name)
    in_structure = any(fuzzy_match(sn, name) for sn in structure_names)
    # Structure-level evidence (a downstream stage) corroborates that
    # correction succeeded even if the corrected transcript text no longer
    # contains the ground truth's exact (possibly pre-canonicalization) wording.
    in_corrected = contains(corrected, name) or in_structure
    # Same canonicalization issue applies at generation: the completeness
    # patch (backend/soap/generator.py) re-adds the canonical structure form
    # (e.g. "Allergic Rhinitis"), not the ground truth's pre-canonicalization
    # wording (e.g. "Seasonal Allergic Rhinitis") — check the soap text against
    # whichever structure name actually fuzzy-matched the ground truth, not
    # just the ground truth's own literal wording.
    canonical_forms = [sn for sn in structure_names if fuzzy_match(sn, name)] + [name]
    in_soap = any(contains(soap_text, form) for form in canonical_forms)

    if not in_corrected:
        return "correction_failed" if not in_raw else "whisper_ok_correction_dropped_it"
    if not in_raw and in_corrected:
        base = "corrected"
    else:
        base = "whisper_ok"
    if not in_structure:
        return f"{base}_then_structuring_failed"
    if not in_soap:
        return f"{base}_then_generation_failed"
    return f"{base}_then_soap_ok"


def process_case(case: dict) -> dict:
    case_id = case["case_id"]
    audio_path = AUDIO_DIR / f"{case_id}.wav"
    print(f"\n--- {case_id} ---")

    model, _ = load_model("base")
    t = transcribe(model, audio_path)
    raw_transcript = t.text

    config = CorrectionConfig()
    correction_result = correct_transcript(raw_transcript, config)
    log_audit_entries("groq", correction_result.audit_log, transcript_id=case_id, transcript_text=raw_transcript)
    corrected_transcript = correction_result.corrected_transcript

    note = generate_soap_from_transcript(corrected_transcript)
    log_soap_output(case_id, note.structured_source, note)

    structure = note.structured_source
    soap_text = " ".join([note.subjective, note.objective, note.assessment, note.plan])

    med_names = [m.name for m in structure.medications]
    cond_names = [c.name for c in structure.conditions]
    allergy_names = [a.allergen for a in structure.allergies]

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

    print(f"  raw_transcript chars: {len(raw_transcript)}, corrections applied: {len(correction_result.corrections)}")
    print(f"  items tracked: {len(item_results)}")
    for r in item_results:
        print(f"    [{r['section']}] {r['name']!r}: {r['outcome']}")

    return {
        "case_id": case_id,
        "category": case["category"],
        "difficulty": case["difficulty"],
        "raw_transcript": raw_transcript,
        "corrected_transcript": corrected_transcript,
        "structured_output": asdict(structure),
        "soap_note": {"subjective": note.subjective, "objective": note.objective,
                      "assessment": note.assessment, "plan": note.plan},
        "item_results": item_results,
    }


def main() -> None:
    selected = json.loads(SELECTED_PATH.read_text(encoding="utf-8"))
    results = []

    for case in selected:
        try:
            results.append(process_case(case))
        except Exception as exc:
            print(f"  ERROR processing {case['case_id']}: {exc}")
            results.append({"case_id": case["case_id"], "category": case["category"],
                             "difficulty": case["difficulty"], "error": str(exc)})
        RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nAll results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
