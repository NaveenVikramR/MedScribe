"""
Phase 1 — Builds a ReviewPackage by reconstructing entirely from existing
audit logs (extraction_audit_log + soap_audit_log). No new LLM calls: the
corrected_transcript is rebuilt by re-applying the logged corrections via
backend.correction.engine.apply_corrections (a pure function), and
structured_output/soap_note come straight from soap_audit_log.
"""

import datetime
from collections import defaultdict

from backend.correction.engine import apply_corrections
from backend.correction.models import AppliedCorrection
from backend.extraction.audit_log import DEFAULT_DB_PATH as CORRECTION_DB_PATH
from backend.extraction.audit_log import fetch_all as fetch_correction_rows
from backend.soap.audit_log import DEFAULT_DB_PATH as SOAP_DB_PATH
from backend.soap.audit_log import fetch_soap_entry
from backend.validation.models import AuditSummary, CorrectionRecord, ReviewPackage, ReviewRequiredItem
from backend.validation.priority import compute_priority_score, detect_priority_flags


def _reconstruct_corrected_transcript(raw_transcript: str, case_rows: list) -> str:
    corrections = [
        AppliedCorrection(
            original_term=r["raw_term"],
            corrected_term=r["retrieved_candidate"],
            category="",
            similarity=r["score"] or 0.0,
            term_id="",
        )
        for r in case_rows
        if r["action"] == "corrected" and r["retrieved_candidate"]
    ]
    return apply_corrections(raw_transcript, corrections)


def _build_candidate_audit_log(case_rows: list) -> list[dict]:
    """Every candidate, in original order — the columns that are actually
    persisted in extraction_audit_log (no confidence/top1_term/top2_term:
    those exist only on the in-memory CandidateAudit during a live request
    and are never written to the table)."""
    return [
        {
            "raw_term": r["raw_term"],
            "action": r["action"],
            "normalized_term": r["normalized_term"],
            "matched_term": r["retrieved_candidate"],
            "matched_via": r["matched_via"],
            "similarity": r["score"],
            "margin": r["margin"],
            "top1_score": r["top1_score"],
            "top2_score": r["top2_score"],
            "model": r["model"],
            "identity_protected": bool(r["identity_protected"]),
            "review_required": bool(r["review_required"]),
        }
        for r in case_rows
    ]


def _build_audit_summary(case_rows: list) -> AuditSummary:
    return AuditSummary(
        total_candidates=len(case_rows),
        corrected_count=sum(1 for r in case_rows if r["action"] == "corrected"),
        flagged_count=sum(1 for r in case_rows if r["action"] == "flagged"),
        review_required_count=sum(1 for r in case_rows if r["action"] == "review_required"),
        identity_protected_count=sum(1 for r in case_rows if r["identity_protected"]),
        ignored_count=sum(1 for r in case_rows if r["action"] == "ignored"),
        alias_matched_count=sum(
            1 for r in case_rows
            if r["matched_via"] == "alias" and r["action"] in ("corrected", "review_required", "flagged")
        ),
    )


def build_review_package(
    transcript_id: str,
    *,
    correction_db_path=CORRECTION_DB_PATH,
    soap_db_path=SOAP_DB_PATH,
) -> ReviewPackage | None:
    all_rows = fetch_correction_rows(correction_db_path)
    case_rows = [r for r in all_rows if r["transcript_id"] == transcript_id]

    if not case_rows:
        return None

    raw_transcript = next((r["transcript_text"] for r in case_rows if r["transcript_text"]), "")
    corrected_transcript = _reconstruct_corrected_transcript(raw_transcript, case_rows)

    corrections = [
        CorrectionRecord(
            original_term=r["raw_term"],
            corrected_term=r["retrieved_candidate"],
            similarity=r["score"] or 0.0,
        )
        for r in case_rows
        if r["action"] == "corrected"
    ]

    review_required_items = [
        ReviewRequiredItem(
            raw_term=r["raw_term"],
            suggested_term=r["retrieved_candidate"],
            similarity=r["score"],
            reason=r["action"],
        )
        for r in case_rows
        if r["action"] in ("review_required", "flagged")
    ]

    soap_entry = fetch_soap_entry(transcript_id, soap_db_path)
    structured_output = soap_entry["structured_output"] if soap_entry else {}
    soap_note = soap_entry["soap_note"] if soap_entry else {}

    flags = detect_priority_flags(case_rows)
    score = compute_priority_score(flags)

    return ReviewPackage(
        case_id=transcript_id,
        raw_transcript=raw_transcript,
        corrected_transcript=corrected_transcript,
        corrections=corrections,
        structured_output=structured_output,
        soap_note=soap_note,
        review_required_items=review_required_items,
        audit_summary=_build_audit_summary(case_rows),
        priority_flags=flags,
        priority_score=score,
        created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        candidate_audit_log=_build_candidate_audit_log(case_rows),
    )


def build_all_review_packages(
    *,
    correction_db_path=CORRECTION_DB_PATH,
    soap_db_path=SOAP_DB_PATH,
) -> list[ReviewPackage]:
    all_rows = fetch_correction_rows(correction_db_path)
    transcript_ids = list(dict.fromkeys(r["transcript_id"] for r in all_rows if r["transcript_id"]))

    packages = []
    for tid in transcript_ids:
        pkg = build_review_package(tid, correction_db_path=correction_db_path, soap_db_path=soap_db_path)
        if pkg is not None:
            packages.append(pkg)
    return packages
