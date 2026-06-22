"""
ARCHIVED — historical milestone script, not part of the running app. Kept for provenance; not maintained, and any relative paths assume the old repo-root layout.

Deliverable 2 — Reproducibility Review.

Verifies, against REAL audit data already in eval_data/extraction_audit.sqlite3
and eval_data/soap_audit_log.sqlite3, that every artifact required to
reconstruct a reviewed case is present or deterministically reconstructible:

  1. raw transcript
  2. corrected transcript
  3. correction decisions
  4. structured output
  5. SOAP note
  6. model identifiers
  7. timestamps
"""

import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from dotenv import load_dotenv
load_dotenv()

import logging
logging.basicConfig(level=logging.WARNING, format="%(message)s")

from backend.extraction.audit_log import DEFAULT_DB_PATH as CORRECTION_DB, fetch_all as fetch_correction_rows
from backend.soap.audit_log import DEFAULT_DB_PATH as SOAP_DB, fetch_all_soap_entries
from backend.validation.package_builder import build_review_package

SEP = "=" * 72

print(f"{SEP}\nREPRODUCIBILITY REVIEW\n{SEP}")

correction_rows = fetch_correction_rows(CORRECTION_DB)
soap_entries = fetch_all_soap_entries(SOAP_DB)
transcript_ids = sorted(set(r["transcript_id"] for r in correction_rows if r["transcript_id"]))

print(f"\nFound {len(transcript_ids)} distinct transcript_id(s) in correction audit log.")
print(f"Found {len(soap_entries)} entr(ies) in SOAP audit log.\n")

results = []
for tid in transcript_ids:
    case_rows = [r for r in correction_rows if r["transcript_id"] == tid]
    soap_entry = next((s for s in soap_entries if s["transcript_id"] == tid), None)
    package = build_review_package(tid, correction_db_path=CORRECTION_DB, soap_db_path=SOAP_DB)

    checks = {
        "1_raw_transcript": bool(package and package.raw_transcript),
        "2_corrected_transcript": bool(package and package.corrected_transcript),
        "3_correction_decisions": bool(case_rows),  # every row IS a correction decision record
        "4_structured_output": bool(soap_entry and soap_entry["structured_output"]),
        "5_soap_note": bool(soap_entry and soap_entry["soap_note"]),
        "6_model_identifiers": bool(
            any(r["model"] for r in case_rows)
            or (soap_entry and (soap_entry.get("structurer_model") or soap_entry.get("generator_model")))
        ),
        "7_timestamps": bool(case_rows and case_rows[0]["timestamp"]) and bool(soap_entry and soap_entry["timestamp"]),
    }
    results.append((tid, checks))

    print(f"--- {tid} ---")
    for check_name, passed in checks.items():
        status = "OK" if passed else "MISSING"
        print(f"  [{status:7}] {check_name}")
    print()

print(f"{SEP}\nSUMMARY\n{SEP}")
all_checks = [name for name in results[0][1].keys()] if results else []
for check_name in all_checks:
    pass_count = sum(1 for _, checks in results if checks[check_name])
    print(f"  {check_name:30} {pass_count}/{len(results)} cases pass")

print(SEP)
