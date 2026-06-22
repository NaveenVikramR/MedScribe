"""
ARCHIVED — historical milestone script, not part of the running app. Kept for provenance; not maintained, and any relative paths assume the old repo-root layout.

Deliverable 6 — Clinical Validation phase demonstration.

1. Runs two real cases through the fully-wired pipeline (correction + SOAP +
   both audit logs) to produce real, reconstructable review packages.
2. Creates synthetic HumanReview records — CLEARLY LABELED AS FABRICATED.
   No clinician has reviewed anything in this system yet; this exists only
   to prove the reporting pipeline computes correctly, not as a real
   acceptance finding. Same honesty stance as backend.coverage's smoke test.
3. Runs the full validation CLI reporting stack against that data.
"""

import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from dotenv import load_dotenv
load_dotenv()

import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("faster_whisper").setLevel(logging.WARNING)

from backend.correction.models import CorrectionConfig
from backend.correction.service import correct_transcript
from backend.extraction.audit_log import log_audit_entries
from backend.soap.audit_log import log_soap_output
from backend.soap.eval_dataset import load_soap_eval_cases
from backend.soap.service import generate_soap_from_transcript
from backend.transcription.engine import load_model, transcribe
from backend.validation.export import export_csv_summary, save_all_review_packages
from backend.validation.models import CorrectionReview, HumanReview, SectionedEditItem, SoapReview
from backend.validation.package_builder import build_all_review_packages
from backend.validation.review_store import submit_review

SEP = "=" * 72


def process_case(transcript_id: str, raw_transcript: str) -> None:
    print(f"\n--- Processing {transcript_id} ---")
    result = correct_transcript(raw_transcript, CorrectionConfig())
    log_audit_entries("groq", result.audit_log, transcript_id=transcript_id, transcript_text=raw_transcript)
    print(f"  Corrections: {len(result.corrections)}")

    note = generate_soap_from_transcript(result.corrected_transcript)
    log_soap_output(transcript_id, note.structured_source, note)
    print(f"  SOAP note generated: {len(note.structured_source.medications)} meds, "
          f"{len(note.structured_source.conditions)} conditions")


# ── Step 1: process two real cases ──────────────────────────────────────────

print(f"{SEP}\nSTEP 1 — Processing real cases through the wired pipeline\n{SEP}")

model, _ = load_model("base")
transcription = transcribe(model, Path("test_audio.wav"))
process_case("validation_case_cardiac", transcription.text)

soap_cases = load_soap_eval_cases(Path("eval_data/soap_seed_dataset.json"))
simple_case = next(c for c in soap_cases if c.case_id == "soap_case_0002_simple_visit")
process_case("validation_case_simple_visit", simple_case.corrected_transcript)


# ── Step 2: build review packages ───────────────────────────────────────────

print(f"\n{SEP}\nSTEP 2 — Building review packages from audit logs\n{SEP}")
packages = build_all_review_packages()
save_all_review_packages(packages)
csv_path = export_csv_summary(packages)
for p in packages:
    print(f"  {p.case_id:30} priority_score={p.priority_score:3}  flags={p.priority_flags}")
print(f"  CSV summary -> {csv_path}")


# ── Step 3: synthetic human reviews (FABRICATED — clearly labeled) ─────────

print(f"\n{SEP}\nSTEP 3 — Submitting SYNTHETIC human reviews (fabricated for demo)\n{SEP}")
print("*** No real clinician has reviewed these cases. These two review records")
print("*** are hand-written by the implementer to demonstrate the reporting")
print("*** pipeline computes correctly — they are NOT real acceptance data. ***\n")

review_1 = HumanReview(
    case_id="validation_case_cardiac",
    reviewer_id="demo_reviewer_1",
    correction_review=CorrectionReview(edit_type="none", notes="All corrections looked right."),
    soap_review=SoapReview(
        edit_type="minor",
        minor_edits=[
            SectionedEditItem(section="plan_items", description="Would have added 'follow-up in 2 weeks' explicitly"),
        ],
        review_notes="Solid note overall, just slightly under-specified on follow-up timing.",
    ),
    review_time_seconds=95.0,
)
submit_review(review_1)
print(f"  Submitted: {review_1.case_id} -> correction={review_1.correction_review.edit_type}, "
      f"soap={review_1.soap_review.edit_type}")

review_2 = HumanReview(
    case_id="validation_case_simple_visit",
    reviewer_id="demo_reviewer_1",
    correction_review=CorrectionReview(edit_type="none"),
    soap_review=SoapReview(
        edit_type="major",
        major_errors=[
            SectionedEditItem(section="plan_items", description="Amoxicillin dosage/duration missing from plan text"),
        ],
        missing_information=[
            SectionedEditItem(section="vitals", description="Temperature was mentioned as 'mild fever' but not quantified"),
        ],
        review_notes="Plan section dropped the specific dosing detail that was in the structured output.",
    ),
    review_time_seconds=60.0,
)
submit_review(review_2)
print(f"  Submitted: {review_2.case_id} -> correction={review_2.correction_review.edit_type}, "
      f"soap={review_2.soap_review.edit_type}")


# ── Step 4: run full validation reporting ───────────────────────────────────

print(f"\n{SEP}\nSTEP 4 — Full validation reporting\n{SEP}")

import sys
from backend.validation.run_validation_cli import main as validation_main

sys.argv = ["run_validation_cli.py", "--metrics", "--dashboard", "--queue"]
validation_main()
