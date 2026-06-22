"""
Traces the two 'Seasonal Allergic Rhinitis' correction regressions
(allergy_discussion_easy_004, allergy_discussion_hard_001) through the full
audit trail: raw transcript, every extracted candidate + its decision-engine
outcome, corrected transcript, structured output, SOAP output.

Goal: determine the exact stage where the term was lost and whether this is
a real pipeline defect or an artifact of this analysis's own substring
matching (the "evaluation artifact" category from the failure-triage
framework).
"""

import json
from pathlib import Path

from backend.correction.engine import apply_corrections
from backend.correction.models import AppliedCorrection
from backend.extraction.audit_log import DEFAULT_DB_PATH as CORRECTION_DB, fetch_all as fetch_correction_rows
from backend.soap.audit_log import DEFAULT_DB_PATH as SOAP_DB, fetch_soap_entry

CASE_IDS = ["allergy_discussion_easy_004", "allergy_discussion_hard_001"]
TARGET_TERM = "seasonal allergic rhinitis"

SEP = "=" * 80


def main() -> None:
    all_rows = fetch_correction_rows(CORRECTION_DB)

    for case_id in CASE_IDS:
        case_rows = [r for r in all_rows if r["transcript_id"] == case_id]
        print(f"\n{SEP}\nCASE: {case_id}\n{SEP}")

        raw_transcript = next((r["transcript_text"] for r in case_rows if r["transcript_text"]), "")
        print(f"\n--- 1. WHISPER (raw) TRANSCRIPT ---")
        print(raw_transcript)
        print(f"\n  Contains '{TARGET_TERM}' (case-insensitive substring)? "
              f"{TARGET_TERM in raw_transcript.lower()}")

        print(f"\n--- 2-5. EXTRACTION CANDIDATES + IDENTITY-PROTECTION + RETRIEVAL + DECISION ---")
        print(f"  Total candidates logged (passed verbatim check): {len(case_rows)}")
        relevant_rows = []
        for r in case_rows:
            is_relevant = (
                "allerg" in r["raw_term"].lower()
                or "rhinitis" in r["raw_term"].lower()
                or (r["normalized_term"] and "rhinitis" in r["normalized_term"].lower())
                or (r["retrieved_candidate"] and "rhinitis" in r["retrieved_candidate"].lower())
            )
            marker = " <== RELEVANT" if is_relevant else ""
            if is_relevant:
                relevant_rows.append(r)
            print(f"  raw_term={r['raw_term']!r:30} normalized={r['normalized_term']!r:30} "
                  f"action={r['action']:18} score={r['score']} matched_via={r['matched_via']} "
                  f"retrieved={r['retrieved_candidate']!r}{marker}")

        if not relevant_rows:
            print(f"\n  *** No candidate row even mentions 'allergy/rhinitis' for this case. ***")
            print(f"  *** This means the term was either never extracted by Groq, or extracted")
            print(f"  *** but discarded by the verbatim-substring check before logging. ***")

        corrections = [
            AppliedCorrection(original_term=r["raw_term"], corrected_term=r["retrieved_candidate"],
                               category="", similarity=r["score"] or 0.0, term_id="")
            for r in case_rows if r["action"] == "corrected" and r["retrieved_candidate"]
        ]
        corrected_transcript = apply_corrections(raw_transcript, corrections)

        print(f"\n--- 6. CORRECTED TRANSCRIPT ---")
        print(corrected_transcript)
        print(f"\n  Contains '{TARGET_TERM}'? {TARGET_TERM in corrected_transcript.lower()}")
        print(f"  Corrections applied: {[(c.original_term, c.corrected_term) for c in corrections]}")

        soap_entry = fetch_soap_entry(case_id, SOAP_DB)
        print(f"\n--- 7. STRUCTURED OUTPUT (conditions section) ---")
        if soap_entry:
            conditions = soap_entry["structured_output"].get("conditions", [])
            print(json.dumps(conditions, indent=2))
        else:
            print("  No SOAP audit entry found.")

        print(f"\n--- 8. SOAP NOTE ---")
        if soap_entry:
            note = soap_entry["soap_note"]
            for section in ("subjective", "objective", "assessment", "plan"):
                print(f"  {section.upper()}: {note.get(section, '')}")
            full_text = " ".join(note.get(s, "") for s in ("subjective", "objective", "assessment", "plan"))
            print(f"\n  SOAP text contains '{TARGET_TERM}'? {TARGET_TERM in full_text.lower()}")


if __name__ == "__main__":
    main()
