"""
Unit tests for the eval runner's confusion classification and fault-tree
diagnosis. DB-dependent helpers (_canonical_id_exists, retrieve_medical_terms)
are monkeypatched — no live database or API access required.

Run:
    python -m pytest backend/evaluation/test_runner.py -v
"""

import backend.evaluation.runner as runner_module
from backend.correction.models import CandidateAudit, ExtractionCandidate
from backend.evaluation.baseline import diff_reports
from backend.evaluation.models import (
    FAILURE_DICTIONARY_COVERAGE,
    FAILURE_EXTRACTION,
    FAILURE_NORMALIZATION,
    FAILURE_RETRIEVAL,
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
from backend.evaluation.runner import _classify_term, _find_matching_audit, run_eval
from backend.rag.retrieve import MedicalMatch


def _expected(canonical_id="MED001", should_correct=True, error_type="word_split") -> ExpectedTerm:
    return ExpectedTerm(
        raw_span="metform in",
        expected_normalized="metformin",
        expected_canonical_term="Metformin Hcl",
        expected_canonical_id=canonical_id,
        category="medication",
        should_correct=should_correct,
        error_type=error_type,
    )


def _audit(
    action="corrected",
    matched_term="Metformin Hcl",
    normalized_term="metformin",
    raw_term="metform in",
    similarity=0.96,
) -> CandidateAudit:
    return CandidateAudit(
        raw_term=raw_term,
        action=action,
        similarity=similarity,
        matched_term=matched_term,
        category="Medication",
        normalized_term=normalized_term,
        confidence=0.9,
    )


class TestFindMatchingAudit:
    def test_exact_match(self):
        audits = [_audit(raw_term="metform in")]
        assert _find_matching_audit("metform in", audits) is audits[0]

    def test_case_insensitive(self):
        audits = [_audit(raw_term="METFORM IN")]
        assert _find_matching_audit("metform in", audits) is audits[0]

    def test_no_match(self):
        audits = [_audit(raw_term="amlotyping")]
        assert _find_matching_audit("metform in", audits) is None


class TestClassifyTerm:
    def test_correct_auto_correct(self):
        outcome, failure = _classify_term(_expected(), _audit(action="corrected"))
        assert outcome == OUTCOME_CORRECT_AUTO_CORRECT
        assert failure is None

    def test_correctly_flagged(self):
        outcome, failure = _classify_term(_expected(), _audit(action="flagged"))
        assert outcome == OUTCOME_CORRECTLY_FLAGGED
        assert failure is None

    def test_review_required_with_right_term_counts_as_correctly_flagged(self):
        outcome, failure = _classify_term(_expected(), _audit(action="review_required"))
        assert outcome == OUTCOME_CORRECTLY_FLAGGED
        assert failure is None

    def test_identity_protected_true_negative_counts_as_correctly_ignored(self):
        outcome, failure = _classify_term(
            _expected(should_correct=False), _audit(action="identity_protected")
        )
        assert outcome == OUTCOME_CORRECTLY_IGNORED
        assert failure is None

    def test_identity_protected_when_should_correct_true_is_not_a_miss(self):
        # Identity protection deliberately declines to "upgrade" an exact
        # canonical/alias match — this is a policy choice, not a failure.
        outcome, failure = _classify_term(_expected(), _audit(action="identity_protected"))
        assert outcome == OUTCOME_CORRECTLY_IGNORED
        assert failure is None

    def test_correctly_ignored_true_negative(self):
        outcome, failure = _classify_term(
            _expected(should_correct=False), _audit(action="ignored")
        )
        assert outcome == OUTCOME_CORRECTLY_IGNORED
        assert failure is None

    def test_spurious_auto_correct(self):
        outcome, failure = _classify_term(
            _expected(should_correct=False), _audit(action="corrected")
        )
        assert outcome == OUTCOME_SPURIOUS_AUTO_CORRECT
        assert failure is None

    def test_silent_miss_no_audit_dictionary_coverage(self, monkeypatch):
        # expected_canonical_id is None -> dictionary_coverage, no DB call needed
        outcome, failure = _classify_term(_expected(canonical_id=None), None)
        assert outcome == OUTCOME_SILENT_MISS
        assert failure == FAILURE_DICTIONARY_COVERAGE

    def test_silent_miss_extraction_failure(self, monkeypatch):
        monkeypatch.setattr(runner_module, "_canonical_id_exists", lambda cid: True)
        outcome, failure = _classify_term(_expected(), None)
        assert outcome == OUTCOME_SILENT_MISS
        assert failure == FAILURE_EXTRACTION

    def test_wrong_auto_correct_normalization_failure(self, monkeypatch):
        monkeypatch.setattr(runner_module, "_canonical_id_exists", lambda cid: True)
        monkeypatch.setattr(
            runner_module,
            "retrieve_medical_terms",
            lambda q, top_k=5: [MedicalMatch(id="MED001", term="Metformin Hcl", category="Medication", similarity=0.99)],
        )
        bad_audit = _audit(action="corrected", matched_term="Wrong Drug", normalized_term="wrong drug")
        outcome, failure = _classify_term(_expected(), bad_audit)
        assert outcome == OUTCOME_WRONG_AUTO_CORRECT
        assert failure == FAILURE_NORMALIZATION

    def test_wrong_auto_correct_retrieval_failure(self, monkeypatch):
        monkeypatch.setattr(runner_module, "_canonical_id_exists", lambda cid: True)
        monkeypatch.setattr(runner_module, "retrieve_medical_terms", lambda q, top_k=5: [])
        bad_audit = _audit(action="corrected", matched_term="Wrong Drug", normalized_term="metformin")
        outcome, failure = _classify_term(_expected(), bad_audit)
        assert outcome == OUTCOME_WRONG_AUTO_CORRECT
        assert failure == FAILURE_RETRIEVAL

    def test_incorrectly_flagged(self, monkeypatch):
        monkeypatch.setattr(runner_module, "_canonical_id_exists", lambda cid: True)
        monkeypatch.setattr(
            runner_module,
            "retrieve_medical_terms",
            lambda q, top_k=5: [MedicalMatch(id="MED001", term="Metformin Hcl", category="Medication", similarity=0.85)],
        )
        bad_audit = _audit(action="flagged", matched_term="Wrong Drug", normalized_term="metformin")
        outcome, failure = _classify_term(_expected(), bad_audit)
        assert outcome == OUTCOME_INCORRECTLY_FLAGGED


class TestRunEval:
    def _case(self, should_correct=True) -> EvalCase:
        return EvalCase(
            case_id="case_test",
            source="synthetic_tts",
            whisper_transcript="Patient takes metform in daily.",
            ground_truth_transcript="Patient takes Metformin daily.",
            expected_terms=[_expected(should_correct=should_correct)],
        )

    def test_full_run_correct_path(self, monkeypatch):
        monkeypatch.setattr(runner_module, "_canonical_id_exists", lambda cid: True)

        def fake_extract(text):
            return [ExtractionCandidate(
                raw_term="metform in", normalized_term="metformin",
                category="medication", confidence=0.95,
            )]

        def fake_retrieve(query, top_k, category):
            return [MedicalMatch(id="MED001", term="Metformin Hcl", category="Medication", similarity=0.96)]

        report = run_eval(
            [self._case()],
            _extract_fn=fake_extract,
            _retrieve_fn=fake_retrieve,
            _identity_check_fn=lambda t: None,
            eval_set_version="test-v1",
            pipeline_version="test-pipeline",
        )

        assert report.num_cases == 1
        assert report.confusion_counts.get(OUTCOME_CORRECT_AUTO_CORRECT) == 1
        assert report.stage_metrics.extraction_recall == 1.0
        assert report.stage_metrics.retrieval_accuracy_at_1 == 1.0
        assert report.wrong_auto_correct_rate == 0.0

    def test_full_run_spurious_extra_candidate(self, monkeypatch):
        monkeypatch.setattr(runner_module, "_canonical_id_exists", lambda cid: True)

        def fake_extract(text):
            return [
                ExtractionCandidate(raw_term="metform in", normalized_term="metformin",
                                     category="medication", confidence=0.95),
                ExtractionCandidate(raw_term="daily", normalized_term="daily",
                                     category="unknown", confidence=0.9),
            ]

        def fake_retrieve(query, top_k, category):
            if query == "metformin":
                return [MedicalMatch(id="MED001", term="Metformin Hcl", category="Medication", similarity=0.96)]
            return [MedicalMatch(id="MED999", term="Some Other Term", category="Medication", similarity=0.95)]

        report = run_eval(
            [self._case()],
            _extract_fn=fake_extract,
            _retrieve_fn=fake_retrieve,
            _identity_check_fn=lambda t: None,
        )

        assert report.confusion_counts.get(OUTCOME_CORRECT_AUTO_CORRECT) == 1
        assert report.confusion_counts.get(OUTCOME_SPURIOUS_AUTO_CORRECT) == 1


class TestDiffReports:
    def _report(self, outcome: str, wrong_rate: float = 0.0) -> EvalReport:
        return EvalReport(
            eval_set_version="v1",
            pipeline_version="p1",
            timestamp="2026-06-19T00:00:00",
            num_cases=1,
            term_outcomes=[
                TermOutcome(
                    case_id="case_1", raw_span="metform in",
                    expected_canonical_term="Metformin Hcl", should_correct=True,
                    actual_action="corrected", actual_corrected_term="Metformin Hcl",
                    actual_similarity=0.96, outcome=outcome, failure_category=None,
                )
            ],
            stage_metrics=StageMetrics(1.0, 1.0, float("nan"), 1.0, 1.0, 1.0),
            confusion_counts={outcome: 1},
            failure_category_counts={},
            wrong_auto_correct_rate=wrong_rate,
        )

    def test_regression_detected(self):
        baseline = self._report(OUTCOME_CORRECT_AUTO_CORRECT)
        candidate = self._report(OUTCOME_WRONG_AUTO_CORRECT, wrong_rate=1.0)
        diff = diff_reports(baseline, candidate)
        assert len(diff["regressed"]) == 1
        assert diff["safety_gate_failed"] is True

    def test_improvement_detected(self):
        baseline = self._report(OUTCOME_WRONG_AUTO_CORRECT, wrong_rate=1.0)
        candidate = self._report(OUTCOME_CORRECT_AUTO_CORRECT, wrong_rate=0.0)
        diff = diff_reports(baseline, candidate)
        assert len(diff["improved"]) == 1
        assert diff["safety_gate_failed"] is False

    def test_no_change(self):
        baseline = self._report(OUTCOME_CORRECT_AUTO_CORRECT)
        candidate = self._report(OUTCOME_CORRECT_AUTO_CORRECT)
        diff = diff_reports(baseline, candidate)
        assert diff["unchanged_count"] == 1
        assert len(diff["regressed"]) == 0
        assert len(diff["improved"]) == 0
