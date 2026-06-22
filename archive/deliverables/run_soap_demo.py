"""
ARCHIVED — historical milestone script, not part of the running app. Kept for provenance; not maintained, and any relative paths assume the old repo-root layout.

Task 5 — Produce example SOAP notes from representative transcripts.

Demo 1: full real end-to-end pipeline — audio file -> FasterWhisper ->
        Groq correction -> SOAP structuring -> SOAP generation.
Demo 2: a second, simpler representative transcript run directly through
        the SOAP service (no audio synthesis needed for this one).

Also runs SOAP evaluation (Task 4) against both seed dataset cases using
real Groq structuring output, and prints the actual computed metrics.
"""

import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from dotenv import load_dotenv
load_dotenv()

import json
import logging
from dataclasses import asdict
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("faster_whisper").setLevel(logging.WARNING)

from backend.correction.models import CorrectionConfig
from backend.correction.service import correct_transcript
from backend.soap.eval_dataset import load_soap_eval_cases
from backend.soap.evaluation import evaluate_structure
from backend.soap.service import generate_soap_from_transcript
from backend.soap.structurer import structure_transcript

SEP = "=" * 72


def print_soap_note(note, label: str) -> None:
    print(f"\n{SEP}\n{label}\n{SEP}")
    print(f"\nSUBJECTIVE:\n{note.subjective}")
    print(f"\nOBJECTIVE:\n{note.objective}")
    print(f"\nASSESSMENT:\n{note.assessment}")
    print(f"\nPLAN:\n{note.plan}")
    print(f"\n--- Structured source (for traceability) ---")
    print(json.dumps(asdict(note.structured_source), indent=2))


def print_metrics(case_id: str, metrics) -> None:
    print(f"\n{SEP}\nSOAP EVAL METRICS — {case_id}\n{SEP}")
    print(f"  section_completeness      {metrics.section_completeness:.3f}")
    print(f"  medication_precision      {metrics.medication_precision:.3f}")
    print(f"  medication_recall         {metrics.medication_recall:.3f}")
    print(f"  condition_precision       {metrics.condition_precision:.3f}")
    print(f"  condition_recall          {metrics.condition_recall:.3f}")
    print(f"  hallucination_rate        {metrics.hallucination_rate:.3f}  (upper-bound proxy, see evaluation.py docstring)")
    print(f"  missing_information_rate  {metrics.missing_information_rate:.3f}")


# ── Demo 1: real end-to-end, audio -> transcription -> correction -> SOAP ──

print(f"{SEP}\nDEMO 1 — Real end-to-end: audio -> Whisper -> Groq correction -> SOAP\n{SEP}")

from backend.transcription.engine import load_model, transcribe

model, _ = load_model("base")
transcription = transcribe(model, Path("test_audio.wav"))
print(f"\nRaw Whisper transcript ({len(transcription.text)} chars):")
print(transcription.text[:300] + ("..." if len(transcription.text) > 300 else ""))

correction_result = correct_transcript(transcription.text, CorrectionConfig())
print(f"\nCorrected transcript ({len(correction_result.corrected_transcript)} chars):")
print(correction_result.corrected_transcript[:300] + "...")
print(f"\nCorrections applied: {len(correction_result.corrections)}")
for c in correction_result.corrections:
    print(f"  {c.original_term!r} -> {c.corrected_term!r}")

soap_note_1 = generate_soap_from_transcript(correction_result.corrected_transcript)
print_soap_note(soap_note_1, "DEMO 1 SOAP NOTE (from real audio pipeline)")


# ── Demo 2: second representative transcript, run directly ────────────────

soap_cases = load_soap_eval_cases(Path("eval_data/soap_seed_dataset.json"))
case_2 = next(c for c in soap_cases if c.case_id == "soap_case_0002_simple_visit")

soap_note_2 = generate_soap_from_transcript(case_2.corrected_transcript)
print_soap_note(soap_note_2, "DEMO 2 SOAP NOTE (simple visit, representative case)")


# ── Task 4: run SOAP evaluation against both seed cases ────────────────────

print(f"\n{SEP}\nTASK 4 — SOAP EVALUATION AGAINST SEED DATASET\n{SEP}")

for case in soap_cases:
    structure = structure_transcript(case.corrected_transcript)
    metrics = evaluate_structure(structure, case.expected_items, case.corrected_transcript)
    print_metrics(case.case_id, metrics)

print(f"\n{SEP}\nDONE\n{SEP}")
