"""
Unit tests for the coverage analysis / active-learning module.

Uses synthetic audit-log row fixtures (plain dicts — same __getitem__
interface as sqlite3.Row, which is all these functions need) rather than
real production data, since the real audit log currently has only 7 rows —
nowhere near enough to verify frequency-ranking logic meaningfully.

Run:
    python -m pytest backend/coverage/test_coverage.py -v
"""

import pytest

from backend.coverage.alias_discovery import discover_alias_candidates
from backend.coverage.analysis import (
    get_low_confidence_retrievals,
    get_review_required_terms,
    get_unmatched_terms,
)
from backend.coverage.dashboard import build_bottleneck_report
from backend.coverage.dictionary_expansion import build_expansion_report, classify_priority
from backend.coverage.eval_growth import generate_draft_eval_cases
from backend.coverage.metrics import compute_coverage_metrics


def _row(
    raw_term="x",
    normalized_term="x",
    action="ignored",
    score=0.5,
    retrieved_candidate=None,
    matched_via=None,
    accepted=False,
    review_required=False,
    identity_protected=False,
    transcript_id=None,
    transcript_text=None,
) -> dict:
    return {
        "raw_term": raw_term,
        "normalized_term": normalized_term,
        "action": action,
        "score": score,
        "retrieved_candidate": retrieved_candidate,
        "matched_via": matched_via,
        "accepted": accepted,
        "review_required": review_required,
        "identity_protected": identity_protected,
        "transcript_id": transcript_id,
        "transcript_text": transcript_text,
    }


class TestGetUnmatchedTerms:
    def test_groups_and_counts_ignored_terms(self):
        rows = [
            _row(raw_term="atorva statin", normalized_term="atorvastatin",
                 action="ignored", score=0.55, retrieved_candidate="Atherosclerosis"),
            _row(raw_term="atorvastatine", normalized_term="atorvastatin",
                 action="ignored", score=0.60, retrieved_candidate="Atherosclerosis"),
            _row(raw_term="metformin", normalized_term="metformin",
                 action="corrected", score=1.0),
        ]
        stats = get_unmatched_terms(rows)
        assert len(stats) == 1
        assert stats[0].normalized_term == "atorvastatin"
        assert stats[0].occurrence_count == 2
        assert stats[0].best_similarity_seen == 0.60

    def test_min_count_filter(self):
        rows = [_row(action="ignored", normalized_term="rare_term", score=0.3)]
        assert get_unmatched_terms(rows, min_count=2) == []
        assert len(get_unmatched_terms(rows, min_count=1)) == 1

    def test_sorted_by_frequency_descending(self):
        rows = (
            [_row(normalized_term="common", action="ignored")] * 5
            + [_row(normalized_term="rare", action="ignored")] * 1
        )
        stats = get_unmatched_terms(rows)
        assert stats[0].normalized_term == "common"
        assert stats[0].occurrence_count == 5


class TestGetReviewRequiredTerms:
    def test_groups_review_required(self):
        rows = [
            _row(raw_term="hydrochlorothyazide", review_required=True, action="review_required",
                 score=1.0, retrieved_candidate="Lisinopril and Hydrochlorothiazide"),
            _row(raw_term="hydrochlorothyazide", review_required=True, action="review_required",
                 score=1.0, retrieved_candidate="Valsartan and Hydrochlorothiazide"),
        ]
        stats = get_review_required_terms(rows)
        assert len(stats) == 1
        assert stats[0].occurrence_count == 2
        assert stats[0].avg_score == 1.0


class TestGetLowConfidenceRetrievals:
    def test_filters_to_weak_band(self):
        rows = [
            _row(normalized_term="a", score=0.95),   # too high — not "weak"
            _row(normalized_term="b", score=0.60),   # in band
            _row(normalized_term="c", score=0.10),   # too low — not "weak", it's a miss
        ]
        stats = get_low_confidence_retrievals(rows, floor=0.5, ceiling=0.80)
        assert len(stats) == 1
        assert stats[0].normalized_term == "b"


class TestDictionaryExpansion:
    def test_classify_priority_thresholds(self):
        assert classify_priority(10) == "HIGH"
        assert classify_priority(5) == "HIGH"
        assert classify_priority(3) == "MEDIUM"
        assert classify_priority(2) == "MEDIUM"
        assert classify_priority(1) == "LOW"

    def test_build_expansion_report_buckets_correctly(self):
        rows = (
            [_row(normalized_term="high_freq", action="ignored")] * 6
            + [_row(normalized_term="med_freq", action="ignored")] * 3
            + [_row(normalized_term="low_freq", action="ignored")] * 1
        )
        report = build_expansion_report(rows)
        assert len(report["HIGH_PRIORITY_ADDITIONS"]) == 1
        assert report["HIGH_PRIORITY_ADDITIONS"][0].normalized_term == "high_freq"
        assert len(report["MEDIUM_PRIORITY_ADDITIONS"]) == 1
        assert len(report["LOW_PRIORITY_ADDITIONS"]) == 1


class TestAliasDiscovery:
    def test_finds_consistent_weak_target(self):
        rows = [
            _row(normalized_term="atorvastatin", score=0.78, retrieved_candidate="Atorvastatin"),
            _row(normalized_term="atorvastatin", score=0.81, retrieved_candidate="Atorvastatin"),
            _row(normalized_term="atorvastatin", score=0.75, retrieved_candidate="Atorvastatin"),
        ]
        suggestions = discover_alias_candidates(
            rows, min_evidence=2, _lookup_id_fn=lambda t: "MED99999"
        )
        assert len(suggestions) == 1
        assert suggestions[0].suggested_alias == "atorvastatin"
        assert suggestions[0].canonical_term == "Atorvastatin"
        assert suggestions[0].supporting_evidence_count == 3
        assert suggestions[0].canonical_id == "MED99999"

    def test_below_min_evidence_excluded(self):
        rows = [_row(normalized_term="x", score=0.7, retrieved_candidate="Y")]
        suggestions = discover_alias_candidates(rows, min_evidence=2)
        assert suggestions == []

    def test_lookup_failure_handled_gracefully(self):
        rows = [
            _row(normalized_term="x", score=0.7, retrieved_candidate="Y"),
            _row(normalized_term="x", score=0.7, retrieved_candidate="Y"),
        ]

        def failing_lookup(term):
            raise RuntimeError("DB down")

        suggestions = discover_alias_candidates(rows, min_evidence=2, _lookup_id_fn=failing_lookup)
        assert len(suggestions) == 1
        assert suggestions[0].canonical_id is None


class TestCoverageMetrics:
    def test_computes_rates_correctly(self):
        rows = [
            _row(action="corrected", accepted=True, matched_via="alias"),
            _row(action="corrected", accepted=True, matched_via="canonical_name"),
            _row(action="review_required", review_required=True, matched_via="alias"),
            _row(action="ignored"),
        ]
        m = compute_coverage_metrics(rows)
        assert m.total_candidates == 4
        assert m.dictionary_hit_rate == 0.5  # 2/4 accepted
        assert m.alias_hit_rate == pytest.approx(2 / 3)  # 2 of 3 successful via alias
        assert m.review_required_rate == 0.25
        assert m.coverage_gap_rate == 0.25

    def test_empty_rows_returns_nan(self):
        m = compute_coverage_metrics([])
        assert m.total_candidates == 0
        assert m.dictionary_hit_rate != m.dictionary_hit_rate  # NaN != NaN


class TestEvalGrowth:
    def test_skips_rows_without_transcript(self):
        rows = [_row(transcript_id=None, transcript_text=None)]
        drafts = generate_draft_eval_cases(rows)
        assert drafts == []

    def test_groups_by_transcript_and_prioritizes_review_required(self):
        rows = [
            _row(raw_term="a", action="corrected", accepted=True,
                 transcript_id="t1", transcript_text="Patient takes a."),
            _row(raw_term="b", action="review_required", review_required=True,
                 transcript_id="t2", transcript_text="Patient takes b."),
        ]
        drafts = generate_draft_eval_cases(rows)
        assert len(drafts) == 2
        # t2 (review_required) should be prioritized ahead of t1 (corrected)
        assert drafts[0].case_id == "draft_t2"
        assert "review_required" in drafts[0].priority_reason

    def test_respects_limit(self):
        rows = [
            _row(transcript_id=f"t{i}", transcript_text=f"text {i}", action="ignored")
            for i in range(10)
        ]
        drafts = generate_draft_eval_cases(rows, limit=3)
        assert len(drafts) == 3


class TestBottleneckDashboard:
    def test_empty_rows_produces_no_entries(self):
        assert build_bottleneck_report([]) == []

    def test_produces_entries_for_each_signal_type(self):
        rows = (
            [_row(normalized_term="missing_drug", action="ignored", score=0.3)] * 6
            + [_row(raw_term="ambiguous_term", review_required=True, action="review_required")] * 6
            + [_row(normalized_term="weak_alias", score=0.75, retrieved_candidate="Canonical")] * 6
        )
        entries = build_bottleneck_report(rows)
        names = {e.name for e in entries}
        assert "Dictionary coverage gaps" in names
        assert "Ambiguous / review-required corrections" in names
        assert "Missing aliases (weak-but-consistent retrieval)" in names

    def test_entries_sorted_high_impact_first(self):
        rows = [_row(normalized_term="x", action="ignored", score=0.3)] * 6
        entries = build_bottleneck_report(rows)
        impacts = [e.estimated_impact for e in entries]
        assert impacts == sorted(impacts, key=lambda i: {"HIGH": 0, "MEDIUM": 1, "LOW": 2}[i])
