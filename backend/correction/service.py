"""
Medical Terminology Correction Service — orchestration layer.

Pipeline:
  raw transcript
    → LLM structured extraction (extractor.py)
        → {raw_term, normalized_term, category, confidence}
    → identity protection: exact-match check against canonical terms/aliases
        → if matched, skip correction entirely (already correct)
    → RAG retrieval on normalized_term, category as a soft hint (engine.py / rag)
    → confidence + similarity + margin fusion decision (engine.py)
    → apply approved corrections (engine.py)
    → CorrectionResult (ready for SOAP note generation)
"""

import logging
from typing import Callable

from backend.correction.engine import (
    apply_corrections,
    check_identity_protection,
    db_category,
    evaluate_candidate,
)
from backend.correction.extractor import extract_medical_candidates
from backend.correction.models import (
    AppliedCorrection,
    CandidateAudit,
    CorrectionConfig,
    CorrectionResult,
    ExtractionCandidate,
    ReviewFlag,
)
from backend.privacy.config import local_only
from backend.rag.retrieve import MedicalMatch, retrieve_medical_terms, term_exists_exact

log = logging.getLogger(__name__)

ExtractFn = Callable[[str], list[ExtractionCandidate]]
RetrieveFn = Callable[[str, int, "str | None"], list[MedicalMatch]]
IdentityCheckFn = Callable[[str], "MedicalMatch | None"]


def _default_retrieve(query: str, top_k: int, category: str | None) -> list[MedicalMatch]:
    """
    Category is a soft hint, not a hard filter: try the category-scoped search
    first, and fall back to an unscoped search if it returns nothing. This
    protects recall against extraction category misclassification.
    """
    if category:
        results = retrieve_medical_terms(query, top_k=top_k, category=category)
        if results:
            return results
    return retrieve_medical_terms(query, top_k=top_k)


def correct_transcript(
    transcript: str,
    config: CorrectionConfig | None = None,
    *,
    _extract_fn: ExtractFn | None = None,
    _retrieve_fn: RetrieveFn | None = None,
    _identity_check_fn: IdentityCheckFn | None = None,
) -> CorrectionResult:
    """
    Run the full correction pipeline on a raw transcript.

    Args:
        transcript:         Raw text from the transcription engine.
        config:             Threshold configuration (defaults to CorrectionConfig()).
        _extract_fn:        Injectable extraction function (for unit testing).
        _retrieve_fn:       Injectable retrieval function — (query, top_k, category) ->
                            list[MedicalMatch] — (for unit testing).
        _identity_check_fn: Injectable exact-match lookup — (raw_term) ->
                            MedicalMatch | None — (for unit testing).

    Returns:
        CorrectionResult with corrected text, audit log, and review flags.
    """
    if config is None:
        config = CorrectionConfig()

    if local_only():
        # MEDSCRIBE_LOCAL_ONLY=1: nothing leaves the machine (docs/SAFETY.md).
        from backend.local import extractor as local_extractor
        from backend.local import retriever as local_retriever
        default_extract, default_retrieve, default_identity = (
            local_extractor.extract_medical_candidates, local_retriever.retrieve, local_retriever.term_exists_exact)
    else:
        default_extract, default_retrieve, default_identity = (
            extract_medical_candidates, _default_retrieve, term_exists_exact)
    extract_fn: ExtractFn = _extract_fn or default_extract
    retrieve_fn: RetrieveFn = _retrieve_fn or default_retrieve
    identity_check_fn: IdentityCheckFn = _identity_check_fn or default_identity

    # Step 1: Extract structured candidates via the LLM
    log.info("Extracting medical candidates from transcript (%d chars)…", len(transcript))
    candidates = extract_fn(transcript)
    log.info("Extracted %d candidate(s).", len(candidates))

    # Step 2-4: Identity protection, then retrieve + evaluate each candidate
    corrections: list[AppliedCorrection] = []
    flags: list[ReviewFlag] = []
    audit_log: list[CandidateAudit] = []

    for candidate in candidates:
        try:
            exact_match = identity_check_fn(candidate.raw_term)
        except Exception as exc:
            log.error("Identity check failed (%s).", type(exc).__name__)
            exact_match = None

        identity_audit = check_identity_protection(candidate, exact_match)
        if identity_audit is not None:
            log.info("Identity-protected a candidate (matched via %s) — skipping correction.",
                     identity_audit.matched_via)
            audit_log.append(identity_audit)
            continue

        try:
            matches = retrieve_fn(
                candidate.normalized_term,
                config.top_k,
                db_category(candidate.category),
            )
        except Exception as exc:
            log.error("RAG lookup failed (%s).", type(exc).__name__)
            audit_log.append(
                CandidateAudit(
                    raw_term=candidate.raw_term,
                    action="ignored",
                    similarity=0.0,
                    normalized_term=candidate.normalized_term,
                    confidence=candidate.confidence,
                )
            )
            continue

        _, audit, correction, flag = evaluate_candidate(candidate, matches, config)
        audit_log.append(audit)
        if correction:
            corrections.append(correction)
        if flag:
            flags.append(flag)

    # Step 5: Apply approved corrections to produce the final transcript
    corrected = apply_corrections(transcript, corrections)

    result = CorrectionResult(
        original_transcript=transcript,
        corrected_transcript=corrected,
        corrections=corrections,
        review_flags=flags,
        audit_log=audit_log,
        candidates_extracted=len(candidates),
    )

    log.info(
        "Correction complete — %d applied, %d flagged, %d review_required, "
        "%d identity_protected, %d ignored.",
        len(corrections),
        sum(1 for a in audit_log if a.action == "flagged"),
        sum(1 for a in audit_log if a.action == "review_required"),
        sum(1 for a in audit_log if a.action == "identity_protected"),
        sum(1 for a in audit_log if a.action == "ignored"),
    )
    return result
