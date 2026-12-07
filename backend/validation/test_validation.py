"""
Unit tests for the Clinical Validation module.

Uses synthetic fixtures throughout — no real human reviews exist yet (no
clinician has used this system), so these tests verify the tooling is
correct, not that any particular finding is real. Same honesty stance
already established for backend.coverage.test_coverage.

Run:
    python -m pytest backend/validation/test_validation.py -v
"""

from pathlib import Path

import pytest

from backend.correction.models import CandidateAudit
from backend.extraction.audit_log import log_audit_entries
from backend.soap.audit_log import log_soap_output
from backend.soap.models import ClinicalStructure, MedicationItem, SOAPNote
from backend.validation.dashboard import (
    acceptance_trend,
    most_common_soap_failures,
    most_frequently_edited_sections,
    rejection_reasons,
)
from backend.validation.export import export_csv_summary, load_review_package, save_review_package
from backend.validation.metrics import (
    compute_clinical_metrics,
    compute_correction_metrics,
    compute_entity_level_metrics,
    compute_operational_metrics,
    compute_soap_metrics,
)
from backend.validation.models import (
    AuditSummary,
    CorrectionReview,
    HumanReview,
    ReviewPackage,
    SectionedEditItem,
    SoapReview,
)
from backend.validation.package_builder import build_review_package
from backend.validation.priority import build_review_queue, compute_priority_score, detect_priority_flags
from backend.validation.review_store import fetch_all_reviews, fetch_review_for_case, submit_review


def _audit(action="corrected", raw_term="x", matched_term="Y", similarity=0.95,
           margin=0.5, identity_protected=False, matched_via=None):
    return CandidateAudit(
        raw_term=raw_term, action=action, similarity=similarity,
        matched_term=matched_term, category="Medication", normalized_term=raw_term,
        confidence=0.9, matched_via=matched_via, margin=margin,
        identity_protected=identity_protected, review_required=(action == "review_required"),
    )


def _row(action="corrected", margin=0.5, identity_protected=False, matched_via=None):
    return {"action": action, "margin": margin, "identity_protected": identity_protected, "matched_via": matched_via}


# ── Phase 5: priority ───────────────────────────────────────────────────────

class TestDetectPriorityFlags:
    def test_review_required_flag(self):
        rows = [_row(action="review_required")]
        assert "review_required" in detect_priority_flags(rows)

    def test_low_margin_flag_independent_of_action(self):
        rows = [_row(action="flagged", margin=0.01)]
        flags = detect_priority_flags(rows, margin_threshold=0.05)
        assert "low_margin" in flags
        assert "flagged" in flags

    def test_multiple_corrections_flag(self):
        rows = [_row(action="corrected"), _row(action="corrected")]
        assert "multiple_corrections" in detect_priority_flags(rows)

    def test_single_correction_no_flag(self):
        rows = [_row(action="corrected")]
        assert "multiple_corrections" not in detect_priority_flags(rows)

    def test_identity_protection_flag(self):
        rows = [_row(action="identity_protected", identity_protected=True)]
        assert "identity_protection" in detect_priority_flags(rows)

    def test_no_flags_for_clean_case(self):
        rows = [_row(action="corrected", margin=0.9)]
        assert detect_priority_flags(rows) == []


class TestComputePriorityScore:
    def test_weighted_sum(self):
        score = compute_priority_score(["review_required", "low_margin"])
        assert score == 5 + 4

    def test_all_flags(self):
        score = compute_priority_score(
            ["review_required", "low_margin", "flagged", "multiple_corrections", "identity_protection"]
        )
        assert score == 5 + 4 + 4 + 2 + 1

    def test_unknown_flag_contributes_zero(self):
        assert compute_priority_score(["nonexistent"]) == 0


class TestBuildReviewQueue:
    def test_sorted_descending(self):
        packages = [
            ReviewPackage(case_id="low", raw_transcript="", corrected_transcript="", priority_score=2),
            ReviewPackage(case_id="high", raw_transcript="", corrected_transcript="", priority_score=9),
            ReviewPackage(case_id="mid", raw_transcript="", corrected_transcript="", priority_score=5),
        ]
        queue = build_review_queue(packages)
        assert [p.case_id for p in queue] == ["high", "mid", "low"]


# ── Phase 1: package_builder (real SQLite, temp paths) ──────────────────────

class TestBuildReviewPackage:
    def test_reconstructs_from_audit_logs(self, tmp_path, monkeypatch):
        # Review packages need the transcript, which is only stored on opt-in (redacted).
        monkeypatch.setenv("MEDSCRIBE_AUDIT_STORE_TRANSCRIPT", "1")
        correction_db = tmp_path / "correction.sqlite3"
        soap_db = tmp_path / "soap.sqlite3"

        audit_log = [
            _audit(action="corrected", raw_term="metform in", matched_term="Metformin", similarity=0.96),
            _audit(action="review_required", raw_term="ambiguous", matched_term="X", margin=0.01),
        ]
        log_audit_entries(
            "groq", audit_log, transcript_id="case_1",
            transcript_text="Patient takes metform in for ambiguous condition.",
            db_path=correction_db,
        )

        structure = ClinicalStructure(medications=[MedicationItem(name="Metformin")])
        note = SOAPNote(subjective="S", objective="O", assessment="A", plan="P", structured_source=structure)
        log_soap_output("case_1", structure, note, db_path=soap_db)

        package = build_review_package("case_1", correction_db_path=correction_db, soap_db_path=soap_db)

        assert package is not None
        assert package.case_id == "case_1"
        assert "Metformin" in package.corrected_transcript
        assert "metform in" not in package.corrected_transcript
        assert len(package.corrections) == 1
        assert len(package.review_required_items) == 1
        assert package.structured_output["medications"][0]["name"] == "Metformin"
        assert package.soap_note["subjective"] == "S"
        assert "review_required" in package.priority_flags
        assert "low_margin" in package.priority_flags
        assert package.priority_score == 5 + 4

    def test_returns_none_for_unknown_case(self, tmp_path):
        correction_db = tmp_path / "correction.sqlite3"
        package = build_review_package("nonexistent", correction_db_path=correction_db, soap_db_path=tmp_path / "soap.sqlite3")
        assert package is None


# ── Phase 1: export ──────────────────────────────────────────────────────────

class TestExport:
    def test_save_and_load_roundtrip(self, tmp_path):
        package = ReviewPackage(
            case_id="case_1", raw_transcript="raw", corrected_transcript="corrected",
            audit_summary=AuditSummary(1, 1, 0, 0, 0, 0, 0),
            priority_flags=["multiple_corrections"], priority_score=2,
        )
        path = save_review_package(package, tmp_path)
        loaded = load_review_package(path)
        assert loaded.case_id == "case_1"
        assert loaded.priority_score == 2

    def test_csv_export(self, tmp_path):
        packages = [
            ReviewPackage(case_id="c1", raw_transcript="", corrected_transcript="",
                          audit_summary=AuditSummary(5, 2, 1, 1, 1, 0, 1), priority_score=7),
        ]
        csv_path = export_csv_summary(packages, tmp_path / "summary.csv")
        content = csv_path.read_text()
        assert "c1" in content
        assert "7" in content


# ── Phase 2: review_store ────────────────────────────────────────────────────

class TestReviewStore:
    def test_submit_and_fetch(self, tmp_path):
        db_path = tmp_path / "reviews.sqlite3"
        review = HumanReview(
            case_id="case_1",
            correction_review=CorrectionReview(edit_type="none"),
            soap_review=SoapReview(
                edit_type="minor",
                minor_edits=[SectionedEditItem(section="medications", description="dosage unclear")],
            ),
            review_time_seconds=45.0,
        )
        submit_review(review, db_path)

        fetched = fetch_review_for_case("case_1", db_path)
        assert fetched is not None
        assert fetched.correction_review.edit_type == "none"
        assert fetched.soap_review.edit_type == "minor"
        assert fetched.soap_review.minor_edits[0].section == "medications"
        assert fetched.review_time_seconds == 45.0

        all_reviews = fetch_all_reviews(db_path)
        assert len(all_reviews) == 1


# ── Phase 3: metrics ─────────────────────────────────────────────────────────

def _review(correction_edit="none", soap_edit="none", **soap_kwargs) -> HumanReview:
    return HumanReview(
        case_id="c",
        correction_review=CorrectionReview(edit_type=correction_edit),
        soap_review=SoapReview(edit_type=soap_edit, **soap_kwargs),
    )


class TestCorrectionMetrics:
    def test_acceptance_and_edit_rate(self):
        reviews = [_review(correction_edit="none"), _review(correction_edit="major")]
        m = compute_correction_metrics(reviews)
        assert m.correction_acceptance_rate == 0.5
        assert m.correction_edit_rate == 0.5

    def test_empty_returns_nan(self):
        m = compute_correction_metrics([])
        assert m.correction_acceptance_rate != m.correction_acceptance_rate


class TestSoapMetrics:
    def test_four_bucket_rates_sum_to_one(self):
        reviews = [
            _review(soap_edit="none"), _review(soap_edit="minor"),
            _review(soap_edit="major"), _review(soap_edit="rejected"),
        ]
        m = compute_soap_metrics(reviews)
        assert m.soap_acceptance_rate == 0.25
        assert m.soap_minor_edit_rate == 0.25
        assert m.soap_major_edit_rate == 0.25
        assert m.soap_rejection_rate == 0.25
        total = (m.soap_acceptance_rate + m.soap_minor_edit_rate
                 + m.soap_major_edit_rate + m.soap_rejection_rate)
        assert total == pytest.approx(1.0)


class TestClinicalMetrics:
    def test_accuracy_per_section(self):
        reviews = [
            _review(soap_edit="major", major_errors=[SectionedEditItem(section="medications", description="wrong drug")]),
            _review(soap_edit="none"),
        ]
        m = compute_clinical_metrics(reviews)
        assert m.medication_accuracy == 0.5  # 1 of 2 cases had a medication error
        assert m.condition_accuracy == 1.0   # no condition errors at all


class TestEntityLevelMetrics:
    def test_precision_recall_from_review_annotations(self):
        package = ReviewPackage(
            case_id="c1", raw_transcript="", corrected_transcript="",
            structured_output={"medications": [{"name": "Metformin"}, {"name": "Hallucinated"}]},
        )
        review = _review(
            soap_edit="major",
            hallucinated_information=[SectionedEditItem(section="medications", description="Hallucinated not real")],
        )
        review.case_id = "c1"

        results = compute_entity_level_metrics([review], {"c1": package})
        meds = results["medications"]
        assert meds.true_positives == 1   # Metformin presumed correct
        assert meds.false_positives == 1  # Hallucinated flagged
        assert meds.precision == 0.5

    def test_missing_information_counts_as_false_negative(self):
        package = ReviewPackage(
            case_id="c1", raw_transcript="", corrected_transcript="",
            structured_output={"medications": [{"name": "Metformin"}]},
        )
        review = _review(
            soap_edit="major",
            missing_information=[SectionedEditItem(section="medications", description="Missed Amlodipine")],
        )
        review.case_id = "c1"

        results = compute_entity_level_metrics([review], {"c1": package})
        meds = results["medications"]
        assert meds.true_positives == 1
        assert meds.false_negatives == 1
        assert meds.recall == 0.5


class TestOperationalMetrics:
    def test_averages(self):
        reviews = [
            HumanReview(case_id="a", correction_review=CorrectionReview(edit_type="none"),
                        soap_review=SoapReview(edit_type="minor", minor_edits=[
                            SectionedEditItem(section="plan_items", description="x")
                        ]), review_time_seconds=30.0),
            HumanReview(case_id="b", correction_review=CorrectionReview(edit_type="none"),
                        soap_review=SoapReview(edit_type="none"), review_time_seconds=60.0),
        ]
        m = compute_operational_metrics(reviews)
        assert m.average_review_time == 45.0
        assert m.average_edits_per_note == 0.5


# ── Phase 4: dashboard ───────────────────────────────────────────────────────

class TestDashboard:
    def test_acceptance_trend_buckets_by_date(self):
        reviews = [
            _review(soap_edit="none"),
        ]
        reviews[0].reviewed_at = "2026-06-20T10:00:00"
        trend = acceptance_trend(reviews)
        assert trend[0]["date"] == "2026-06-20"
        assert trend[0]["acceptance_rate"] == 1.0

    def test_rejection_reasons_only_from_rejected_cases(self):
        accepted = _review(soap_edit="none")
        rejected = _review(
            soap_edit="rejected",
            major_errors=[SectionedEditItem(section="medications", description="wrong drug entirely")],
        )
        reasons = rejection_reasons([accepted, rejected])
        assert reasons["wrong drug entirely"] == 1

    def test_most_common_soap_failures_aggregates_across_lists(self):
        review = _review(
            soap_edit="major",
            major_errors=[SectionedEditItem(section="medications", description="dup")],
            missing_information=[SectionedEditItem(section="medications", description="dup")],
        )
        failures = most_common_soap_failures([review])
        assert failures["[medications] dup"] == 2

    def test_most_frequently_edited_sections(self):
        review = _review(
            soap_edit="minor",
            minor_edits=[
                SectionedEditItem(section="plan_items", description="a"),
                SectionedEditItem(section="plan_items", description="b"),
            ],
        )
        sections = most_frequently_edited_sections([review])
        assert sections["plan_items"] == 2
