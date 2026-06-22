"""
Eval runner: executes the correction pipeline against an eval dataset,
classifies each expected term into a confusion-matrix outcome, and — for
failures — walks the ordered fault tree (dictionary coverage -> extraction
-> normalization -> retrieval -> threshold) to attribute blame to the
earliest stage that actually broke.
"""

import datetime
import logging

from backend.correction.models import CandidateAudit, CorrectionConfig
from backend.correction.service import correct_transcript
from backend.evaluation.models import (
    FAILURE_DICTIONARY_COVERAGE,
    FAILURE_EXTRACTION,
    FAILURE_NORMALIZATION,
    FAILURE_RETRIEVAL,
    FAILURE_THRESHOLD,
    OUTCOME_CORRECT_AUTO_CORRECT,
    OUTCOME_CORRECTLY_FLAGGED,
    OUTCOME_CORRECTLY_IGNORED,
    OUTCOME_INCORRECTLY_FLAGGED,
    OUTCOME_SILENT_MISS,
    OUTCOME_SPURIOUS_AUTO_CORRECT,
    OUTCOME_WRONG_AUTO_CORRECT,
    EvalCase,
    EvalReport,
    ExpectedTerm,
    StageMetrics,
    TermOutcome,
)
from backend.rag.db import db_cursor
from backend.rag.retrieve import retrieve_medical_terms

log = logging.getLogger(__name__)


def _find_matching_audit(raw_span: str, audit_log: list[CandidateAudit]) -> CandidateAudit | None:
    key = raw_span.lower()
    for a in audit_log:
        if a.raw_term.lower() == key:
            return a
    for a in audit_log:
        if key in a.raw_term.lower() or a.raw_term.lower() in key:
            return a
    return None


def _canonical_id_exists(canonical_id: str) -> bool:
    with db_cursor() as cur:
        cur.execute("SELECT 1 FROM medical_terms WHERE id = %s;", (canonical_id,))
        return cur.fetchone() is not None


def _diagnose_failure(expected: ExpectedTerm, audit: CandidateAudit | None) -> str:
    """
    Ordered fault tree. Attributes a failure to the earliest pipeline stage
    that actually broke, using a counterfactual RAG query (with the ground
    truth normalized term) to distinguish normalization from retrieval.
    """
    if expected.expected_canonical_id is None:
        return FAILURE_DICTIONARY_COVERAGE
    if not _canonical_id_exists(expected.expected_canonical_id):
        return FAILURE_DICTIONARY_COVERAGE

    if audit is None:
        return FAILURE_EXTRACTION

    counterfactual = retrieve_medical_terms(expected.expected_normalized, top_k=5)
    counterfactual_hit = next(
        (m for m in counterfactual if m["id"] == expected.expected_canonical_id), None
    )

    if counterfactual_hit is None:
        return FAILURE_RETRIEVAL

    if audit.normalized_term and audit.normalized_term.lower() != expected.expected_normalized.lower():
        return FAILURE_NORMALIZATION

    return FAILURE_THRESHOLD


def _classify_term(
    expected: ExpectedTerm, audit: CandidateAudit | None
) -> tuple[str, str | None]:
    if not expected.should_correct:
        if audit is None or audit.action in ("ignored", "identity_protected"):
            return OUTCOME_CORRECTLY_IGNORED, None
        if audit.action == "corrected":
            return OUTCOME_SPURIOUS_AUTO_CORRECT, None
        return OUTCOME_INCORRECTLY_FLAGGED, None

    if audit is None:
        return OUTCOME_SILENT_MISS, _diagnose_failure(expected, None)

    matched_right_term = (
        audit.matched_term is not None
        and audit.matched_term.lower() == expected.expected_canonical_term.lower()
    )

    if audit.action == "identity_protected":
        # raw_term already exactly matched a canonical term/alias — treat as
        # a successful, deliberate no-op rather than a miss, regardless of
        # whether expected_canonical_term differs (e.g. a salt-form upgrade
        # that identity protection intentionally declines to make).
        return OUTCOME_CORRECTLY_IGNORED, None

    if audit.action == "corrected":
        if matched_right_term:
            return OUTCOME_CORRECT_AUTO_CORRECT, None
        return OUTCOME_WRONG_AUTO_CORRECT, _diagnose_failure(expected, audit)

    if audit.action in ("flagged", "review_required"):
        if matched_right_term:
            return OUTCOME_CORRECTLY_FLAGGED, None
        return OUTCOME_INCORRECTLY_FLAGGED, _diagnose_failure(expected, audit)

    # action == "ignored"
    return OUTCOME_SILENT_MISS, _diagnose_failure(expected, audit)


def run_eval(
    cases: list[EvalCase],
    config: CorrectionConfig | None = None,
    *,
    _extract_fn=None,
    _retrieve_fn=None,
    _identity_check_fn=None,
    eval_set_version: str = "unknown",
    pipeline_version: str = "unknown",
) -> EvalReport:
    config = config or CorrectionConfig()

    term_outcomes: list[TermOutcome] = []

    extraction_expected_total = 0
    extraction_recall_hits = 0
    candidates_total = 0
    candidates_matched = 0
    normalization_total = 0
    normalization_correct = 0
    retrieval_total = 0
    retrieval_at1_correct = 0
    retrieval_recallk_correct = 0

    for case in cases:
        result = correct_transcript(
            case.whisper_transcript,
            config,
            _extract_fn=_extract_fn,
            _retrieve_fn=_retrieve_fn,
            _identity_check_fn=_identity_check_fn,
        )

        matched_audit_ids: set[int] = set()
        candidates_total += len(result.audit_log)

        for expected in case.expected_terms:
            audit = _find_matching_audit(expected.raw_span, result.audit_log)
            if audit is not None:
                matched_audit_ids.add(id(audit))

            outcome, failure_category = _classify_term(expected, audit)

            term_outcomes.append(
                TermOutcome(
                    case_id=case.case_id,
                    raw_span=expected.raw_span,
                    expected_canonical_term=expected.expected_canonical_term,
                    should_correct=expected.should_correct,
                    actual_action=audit.action if audit else None,
                    actual_corrected_term=audit.matched_term if audit else None,
                    actual_similarity=audit.similarity if audit else None,
                    outcome=outcome,
                    failure_category=failure_category,
                    matched_via=audit.matched_via if audit else None,
                )
            )

            if expected.should_correct:
                extraction_expected_total += 1
                if audit is not None:
                    extraction_recall_hits += 1
                    candidates_matched += 1

                    normalization_total += 1
                    if audit.normalized_term and audit.normalized_term.lower() == expected.expected_normalized.lower():
                        normalization_correct += 1

                    retrieval_total += 1
                    if audit.matched_term and audit.matched_term.lower() == expected.expected_canonical_term.lower():
                        retrieval_at1_correct += 1
                        retrieval_recallk_correct += 1
                    elif expected.expected_canonical_id is not None and _canonical_id_exists(expected.expected_canonical_id):
                        counterfactual = retrieve_medical_terms(expected.expected_normalized, top_k=5)
                        if any(m["id"] == expected.expected_canonical_id for m in counterfactual):
                            retrieval_recallk_correct += 1

        # Any audit entries not claimed by an expected_term are spurious.
        for audit in result.audit_log:
            if id(audit) in matched_audit_ids:
                continue
            if audit.action in ("corrected", "flagged"):
                outcome = (
                    OUTCOME_SPURIOUS_AUTO_CORRECT
                    if audit.action == "corrected"
                    else OUTCOME_INCORRECTLY_FLAGGED
                )
                term_outcomes.append(
                    TermOutcome(
                        case_id=case.case_id,
                        raw_span=audit.raw_term,
                        expected_canonical_term="(none expected)",
                        should_correct=False,
                        actual_action=audit.action,
                        actual_corrected_term=audit.matched_term,
                        actual_similarity=audit.similarity,
                        outcome=outcome,
                        failure_category=None,
                    )
                )

    successful_outcomes = (OUTCOME_CORRECT_AUTO_CORRECT, OUTCOME_CORRECTLY_FLAGGED)
    successful_with_via = [
        t for t in term_outcomes if t.outcome in successful_outcomes and t.matched_via
    ]
    alias_hits = sum(1 for t in successful_with_via if t.matched_via == "alias")

    stage_metrics = StageMetrics(
        extraction_recall=_safe_div(extraction_recall_hits, extraction_expected_total),
        extraction_precision=_safe_div(candidates_matched, candidates_total),
        raw_term_fidelity_rate=float("nan"),  # not measurable without extractor.py instrumentation — see notes
        normalization_accuracy=_safe_div(normalization_correct, normalization_total),
        retrieval_accuracy_at_1=_safe_div(retrieval_at1_correct, retrieval_total),
        retrieval_recall_at_k=_safe_div(retrieval_recallk_correct, retrieval_total),
        alias_contribution_rate=_safe_div(alias_hits, len(successful_with_via)),
    )

    confusion_counts: dict[str, int] = {}
    failure_category_counts: dict[str, int] = {}
    for t in term_outcomes:
        confusion_counts[t.outcome] = confusion_counts.get(t.outcome, 0) + 1
        if t.failure_category:
            failure_category_counts[t.failure_category] = (
                failure_category_counts.get(t.failure_category, 0) + 1
            )

    total_should_correct = sum(1 for t in term_outcomes if t.should_correct)
    wrong_auto_correct_count = confusion_counts.get(OUTCOME_WRONG_AUTO_CORRECT, 0)

    return EvalReport(
        eval_set_version=eval_set_version,
        pipeline_version=pipeline_version,
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        num_cases=len(cases),
        term_outcomes=term_outcomes,
        stage_metrics=stage_metrics,
        confusion_counts=confusion_counts,
        failure_category_counts=failure_category_counts,
        wrong_auto_correct_rate=_safe_div(wrong_auto_correct_count, total_should_correct),
    )


def _safe_div(num: float, denom: float) -> float:
    return num / denom if denom else float("nan")
