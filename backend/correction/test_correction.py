"""
Unit tests for the Medical Terminology Correction Service.

No infrastructure required — the LLM and RAG are mocked via dependency injection.

Run:
    python -m pytest backend/correction/test_correction.py -v
"""

import pytest

from backend.correction.engine import (
    apply_corrections,
    check_identity_protection,
    db_category,
    evaluate_candidate,
    summarize_actions,
)
from backend.correction.extractor import _CandidateSchema, _postprocess_candidates
from backend.correction.models import (
    AppliedCorrection,
    CorrectionConfig,
    ExtractionCandidate,
)
from backend.correction.service import _default_retrieve, correct_transcript
from backend.rag.retrieve import MedicalMatch


# ── Helpers ───────────────────────────────────────────────────────────────────

def _match(
    term: str,
    category: str,
    similarity: float,
    id_: str = "M001",
) -> MedicalMatch:
    return MedicalMatch(id=id_, term=term, category=category, similarity=similarity)


def _candidate(
    raw_term: str,
    normalized_term: str,
    category: str = "medication",
    confidence: float = 0.95,
) -> ExtractionCandidate:
    return ExtractionCandidate(
        raw_term=raw_term,
        normalized_term=normalized_term,
        category=category,
        confidence=confidence,
    )


# ── Engine: db_category ─────────────────────────────────────────────────────

class TestDbCategory:
    def test_maps_known_categories(self):
        assert db_category("medication") == "Medication"
        assert db_category("disease") == "Disease"
        assert db_category("treatment") == "Treatment"

    def test_case_insensitive(self):
        assert db_category("MEDICATION") == "Medication"

    def test_unknown_maps_to_none(self):
        assert db_category("unknown") is None
        assert db_category("garbage") is None


# ── Engine: evaluate_candidate ─────────────────────────────────────────────────

class TestEvaluateCandidate:
    cfg = CorrectionConfig(
        auto_correct_threshold=0.90,
        review_threshold=0.80,
        confidence_threshold=0.70,
    )

    def test_auto_correct_when_similarity_and_confidence_high(self):
        candidate = _candidate("metform in", "metformin", confidence=0.96)
        matches = [_match("Metformin", "Medication", 0.95)]
        action, audit, correction, flag = evaluate_candidate(candidate, matches, self.cfg)
        assert action == "corrected"
        assert correction is not None
        assert correction.original_term == "metform in"
        assert correction.corrected_term == "Metformin"
        assert flag is None

    def test_flag_when_similarity_high_but_confidence_low(self):
        candidate = _candidate("amlotyping", "amlodipine", confidence=0.45)
        matches = [_match("Amlodipine", "Medication", 0.95)]
        action, audit, correction, flag = evaluate_candidate(candidate, matches, self.cfg)
        assert action == "flagged"
        assert correction is None
        assert flag is not None
        assert "extraction confidence" in flag.reason

    def test_flag_between_similarity_thresholds(self):
        candidate = _candidate("insuleen", "insulin", confidence=0.95)
        matches = [_match("Insulin", "Medication", 0.84)]
        action, audit, correction, flag = evaluate_candidate(candidate, matches, self.cfg)
        assert action == "flagged"
        assert flag is not None
        assert flag.suggested_term == "Insulin"
        assert correction is None

    def test_ignore_below_review_threshold(self):
        candidate = _candidate("xyz123", "xyz123", confidence=0.95)
        matches = [_match("Aspirin", "Medication", 0.60)]
        action, audit, correction, flag = evaluate_candidate(candidate, matches, self.cfg)
        assert action == "ignored"
        assert correction is None
        assert flag is None

    def test_ignore_empty_matches(self):
        candidate = _candidate("something", "something", confidence=0.95)
        action, audit, correction, flag = evaluate_candidate(candidate, [], self.cfg)
        assert action == "ignored"
        assert audit.similarity == 0.0
        assert correction is None
        assert flag is None

    def test_audit_carries_raw_normalized_and_confidence(self):
        candidate = _candidate("metform in", "metformin", confidence=0.96)
        matches = [_match("Metformin", "Medication", 0.95)]
        _, audit, _, _ = evaluate_candidate(candidate, matches, self.cfg)
        assert audit.raw_term == "metform in"
        assert audit.normalized_term == "metformin"
        assert audit.confidence == 0.96
        assert audit.matched_term == "Metformin"

    def test_ambiguous_margin_downgrades_to_review_required(self):
        # Both candidates pass similarity+confidence, but they're too close
        # together to trust automatically.
        cfg = CorrectionConfig(
            auto_correct_threshold=0.90, review_threshold=0.80,
            confidence_threshold=0.70, margin_threshold=0.05,
        )
        candidate = _candidate("amoxicilin", "amoxicillin", confidence=0.95)
        matches = [
            _match("Amoxicillin", "Medication", 0.95, "M001"),
            _match("Amoxapine", "Medication", 0.93, "M002"),  # margin = 0.02 < 0.05
        ]
        action, audit, correction, flag = evaluate_candidate(candidate, matches, cfg)
        assert action == "review_required"
        assert correction is None
        assert flag is not None
        assert audit.review_required is True
        assert audit.margin == pytest.approx(0.02, abs=1e-9)
        assert audit.top1_term == "Amoxicillin"
        assert audit.top2_term == "Amoxapine"

    def test_clear_margin_still_auto_corrects(self):
        cfg = CorrectionConfig(
            auto_correct_threshold=0.90, review_threshold=0.80,
            confidence_threshold=0.70, margin_threshold=0.05,
        )
        candidate = _candidate("metform in", "metformin", confidence=0.96)
        matches = [
            _match("Metformin", "Medication", 0.97, "M001"),
            _match("Methotrexate", "Medication", 0.60, "M002"),  # margin = 0.37
        ]
        action, audit, correction, flag = evaluate_candidate(candidate, matches, cfg)
        assert action == "corrected"
        assert audit.margin == pytest.approx(0.37, abs=1e-9)

    def test_no_second_candidate_means_unambiguous(self):
        cfg = CorrectionConfig(margin_threshold=0.05)
        candidate = _candidate("metform in", "metformin", confidence=0.96)
        matches = [_match("Metformin", "Medication", 0.95, "M001")]
        action, audit, correction, flag = evaluate_candidate(candidate, matches, cfg)
        assert action == "corrected"
        assert audit.top2_term is None
        assert audit.margin == pytest.approx(0.95, abs=1e-9)

    def test_matched_via_propagated_to_audit(self):
        candidate = _candidate("metform in", "metformin", confidence=0.96)
        matches = [MedicalMatch(id="M001", term="Metformin", category="Medication",
                                 similarity=0.95, matched_via="alias")]
        _, audit, _, _ = evaluate_candidate(candidate, matches, self.cfg)
        assert audit.matched_via == "alias"


# ── Engine: apply_corrections ──────────────────────────────────────────────────

class TestApplyCorrections:
    def test_word_boundary_replacement(self):
        corrections = [
            AppliedCorrection(
                original_term="metaformin",
                corrected_term="Metformin",
                category="Medication",
                similarity=0.95,
                term_id="M001",
            )
        ]
        result = apply_corrections(
            "Patient is taking metaformin twice daily.", corrections
        )
        assert "Metformin" in result
        assert "metaformin" not in result

    def test_case_insensitive_match(self):
        corrections = [
            AppliedCorrection(
                original_term="HYPERTENSHUN",
                corrected_term="Hypertension",
                category="Disease",
                similarity=0.91,
                term_id="D001",
            )
        ]
        result = apply_corrections("Diagnosis: HYPERTENSHUN confirmed.", corrections)
        assert "Hypertension" in result
        assert "HYPERTENSHUN" not in result

    def test_no_replacement_when_terms_identical(self):
        corrections = [
            AppliedCorrection(
                original_term="Metformin",
                corrected_term="Metformin",
                category="Medication",
                similarity=1.0,
                term_id="M001",
            )
        ]
        original = "Patient takes Metformin."
        assert apply_corrections(original, corrections) == original

    def test_partial_word_not_replaced(self):
        corrections = [
            AppliedCorrection(
                original_term="form",
                corrected_term="FORM",
                category="Other",
                similarity=0.95,
                term_id="X001",
            )
        ]
        original = "Patient filled the inform form correctly."
        result = apply_corrections(original, corrections)
        assert "inform" in result
        assert result.count("FORM") == 1

    def test_multiple_corrections_applied(self):
        corrections = [
            AppliedCorrection("metaformin", "Metformin", "Medication", 0.96, "M001"),
            AppliedCorrection("dibeties", "Diabetes", "Disease", 0.91, "D001"),
        ]
        result = apply_corrections(
            "Patient has dibeties and takes metaformin.", corrections
        )
        assert "Metformin" in result
        assert "Diabetes" in result


# ── Extractor: _postprocess_candidates ─────────────────────────────────────────

class TestPostprocessCandidates:
    def test_discards_non_verbatim_raw_term(self):
        transcript = "Patient is taking metaformin daily."
        raw = [_CandidateSchema(
            raw_term="metformin",  # not literally in transcript ("metaformin" is)
            normalized_term="metformin",
            category="medication",
            confidence=0.9,
        )]
        result = _postprocess_candidates(transcript, raw)
        assert result == []

    def test_keeps_verbatim_match_case_insensitive(self):
        transcript = "Patient is taking METAFORMIN daily."
        raw = [_CandidateSchema(
            raw_term="METAFORMIN",
            normalized_term="metformin",
            category="medication",
            confidence=0.9,
        )]
        result = _postprocess_candidates(transcript, raw)
        assert len(result) == 1
        assert result[0].raw_term == "METAFORMIN"

    def test_dedupes_case_insensitive(self):
        transcript = "metformin metformin"
        raw = [
            _CandidateSchema(raw_term="metformin", normalized_term="metformin",
                              category="medication", confidence=0.9),
            _CandidateSchema(raw_term="Metformin", normalized_term="metformin",
                              category="medication", confidence=0.9),
        ]
        result = _postprocess_candidates(transcript, raw)
        assert len(result) == 1

    def test_unknown_category_normalized(self):
        transcript = "foo bar"
        raw = [_CandidateSchema(raw_term="foo", normalized_term="foo",
                                 category="not_a_real_category", confidence=0.5)]
        result = _postprocess_candidates(transcript, raw)
        assert result[0].category == "unknown"

    def test_confidence_clamped(self):
        transcript = "foo"
        raw = [_CandidateSchema(raw_term="foo", normalized_term="foo",
                                 category="medication", confidence=1.5)]
        result = _postprocess_candidates(transcript, raw)
        assert result[0].confidence == 1.0


# ── Service: correct_transcript ────────────────────────────────────────────────

SAMPLE_TRANSCRIPT = "Patient takes metaformin 500mg for dibeties type 2."


def _extract_candidates(text: str) -> list[ExtractionCandidate]:
    return [
        _candidate("metaformin", "metformin", "medication", 0.96),
        _candidate("dibeties", "diabetes", "disease", 0.91),
    ]


def _retrieve_high(query: str, k: int, category: str | None) -> list[MedicalMatch]:
    data: dict[str, list[MedicalMatch]] = {
        "metformin": [_match("Metformin", "Medication", 0.96, "M001")],
        "diabetes":  [_match("Diabetes",  "Disease",    0.91, "D001")],
    }
    return data.get(query, [])


def _retrieve_mid(query: str, k: int, category: str | None) -> list[MedicalMatch]:
    return [_match("Metformin", "Medication", 0.85, "M001")]


def _retrieve_low(query: str, k: int, category: str | None) -> list[MedicalMatch]:
    return [_match("Aspirin", "Medication", 0.50, "M999")]


_NO_IDENTITY_MATCH = lambda raw_term: None  # noqa: E731 — disables identity protection in tests that don't test it


class TestCorrectTranscript:
    def test_corrections_applied_above_threshold(self):
        result = correct_transcript(
            SAMPLE_TRANSCRIPT,
            _extract_fn=_extract_candidates,
            _retrieve_fn=_retrieve_high,
            _identity_check_fn=_NO_IDENTITY_MATCH,
        )
        assert "Metformin" in result.corrected_transcript
        assert "Diabetes" in result.corrected_transcript
        assert len(result.corrections) == 2
        assert len(result.review_flags) == 0
        assert result.candidates_extracted == 2

    def test_flags_when_similarity_mid_range(self):
        result = correct_transcript(
            SAMPLE_TRANSCRIPT,
            _extract_fn=_extract_candidates,
            _retrieve_fn=_retrieve_mid,
            _identity_check_fn=_NO_IDENTITY_MATCH,
        )
        assert len(result.review_flags) == 2
        assert len(result.corrections) == 0
        assert result.corrected_transcript == SAMPLE_TRANSCRIPT

    def test_no_change_when_similarity_low(self):
        result = correct_transcript(
            SAMPLE_TRANSCRIPT,
            _extract_fn=_extract_candidates,
            _retrieve_fn=_retrieve_low,
            _identity_check_fn=_NO_IDENTITY_MATCH,
        )
        assert result.corrected_transcript == SAMPLE_TRANSCRIPT
        assert len(result.corrections) == 0
        assert len(result.review_flags) == 0

    def test_low_confidence_downgrades_to_flag_despite_high_similarity(self):
        def low_confidence_extract(text: str) -> list[ExtractionCandidate]:
            return [_candidate("amlotyping", "amlodipine", "medication", confidence=0.40)]

        def high_sim_retrieve(query: str, k: int, category: str | None) -> list[MedicalMatch]:
            return [_match("Amlodipine", "Medication", 0.95, "M002")]

        result = correct_transcript(
            "Patient takes amlotyping daily.",
            _extract_fn=low_confidence_extract,
            _retrieve_fn=high_sim_retrieve,
            _identity_check_fn=_NO_IDENTITY_MATCH,
        )
        assert len(result.corrections) == 0
        assert len(result.review_flags) == 1
        assert result.review_flags[0].suggested_term == "Amlodipine"

    def test_empty_transcript(self):
        result = correct_transcript(
            "",
            _extract_fn=lambda t: [],
            _retrieve_fn=_retrieve_high,
            _identity_check_fn=_NO_IDENTITY_MATCH,
        )
        assert result.corrected_transcript == ""
        assert result.candidates_extracted == 0
        assert result.corrections == []

    def test_audit_log_populated(self):
        result = correct_transcript(
            SAMPLE_TRANSCRIPT,
            _extract_fn=_extract_candidates,
            _retrieve_fn=_retrieve_high,
            _identity_check_fn=_NO_IDENTITY_MATCH,
        )
        assert len(result.audit_log) == 2
        by_raw = {a.raw_term: a.action for a in result.audit_log}
        assert by_raw["metaformin"] == "corrected"
        assert by_raw["dibeties"] == "corrected"

    def test_rag_failure_handled_gracefully(self):
        def failing_retrieve(query: str, k: int, category: str | None) -> list[MedicalMatch]:
            raise RuntimeError("DB connection failed")

        result = correct_transcript(
            SAMPLE_TRANSCRIPT,
            _extract_fn=_extract_candidates,
            _retrieve_fn=failing_retrieve,
            _identity_check_fn=_NO_IDENTITY_MATCH,
        )
        assert result.corrected_transcript == SAMPLE_TRANSCRIPT
        assert all(a.action == "ignored" for a in result.audit_log)

    def test_no_candidates_leaves_transcript_unchanged(self):
        result = correct_transcript(
            SAMPLE_TRANSCRIPT,
            _extract_fn=lambda t: [],
            _retrieve_fn=_retrieve_high,
            _identity_check_fn=_NO_IDENTITY_MATCH,
        )
        assert result.corrected_transcript == SAMPLE_TRANSCRIPT
        assert result.candidates_extracted == 0

    def test_custom_thresholds_respected(self):
        config = CorrectionConfig(
            auto_correct_threshold=0.85,
            review_threshold=0.70,
            confidence_threshold=0.70,
        )
        result = correct_transcript(
            SAMPLE_TRANSCRIPT,
            config=config,
            _extract_fn=_extract_candidates,
            _retrieve_fn=_retrieve_mid,  # returns similarity=0.85
            _identity_check_fn=_NO_IDENTITY_MATCH,
        )
        assert len(result.corrections) == 2
        assert len(result.review_flags) == 0

    def test_identity_protection_skips_correction(self):
        def exact_match_metformin(raw_term: str):
            if raw_term.lower() == "metformin":
                return _match("Metformin Hcl", "Medication", 1.0, "M001")
            return None

        result = correct_transcript(
            "Patient takes Metformin daily.",
            _extract_fn=lambda t: [_candidate("Metformin", "metformin", "medication", 0.95)],
            _retrieve_fn=_retrieve_high,  # should never be called
            _identity_check_fn=exact_match_metformin,
        )
        assert result.corrected_transcript == "Patient takes Metformin daily."
        assert len(result.corrections) == 0
        assert len(result.audit_log) == 1
        assert result.audit_log[0].action == "identity_protected"
        assert result.audit_log[0].identity_protected is True

    def test_identity_check_failure_falls_through_to_retrieval(self):
        def failing_identity_check(raw_term: str):
            raise RuntimeError("DB down")

        result = correct_transcript(
            SAMPLE_TRANSCRIPT,
            _extract_fn=_extract_candidates,
            _retrieve_fn=_retrieve_high,
            _identity_check_fn=failing_identity_check,
        )
        # Identity check errors should not block correction — falls through to RAG.
        assert len(result.corrections) == 2

class TestDefaultRetrieveSoftCategoryFallback:
    """
    _default_retrieve treats category as a soft hint: if the category-scoped
    RAG search returns nothing (e.g. Gemini misclassified the category), it
    falls back to an unscoped search rather than losing the candidate.
    """

    def test_falls_back_to_unscoped_when_category_scoped_is_empty(self, monkeypatch):
        calls = []

        def fake_retrieve_medical_terms(query, top_k=5, category=None):
            calls.append(category)
            if category is not None:
                return []
            return [_match("Metformin", "Medication", 0.95, "M001")]

        monkeypatch.setattr(
            "backend.correction.service.retrieve_medical_terms",
            fake_retrieve_medical_terms,
        )

        results = _default_retrieve("metformin", 3, "Disease")
        assert calls == ["Disease", None]
        assert len(results) == 1
        assert results[0]["term"] == "Metformin"

    def test_no_fallback_needed_when_category_scoped_succeeds(self, monkeypatch):
        calls = []

        def fake_retrieve_medical_terms(query, top_k=5, category=None):
            calls.append(category)
            return [_match("Metformin", "Medication", 0.95, "M001")]

        monkeypatch.setattr(
            "backend.correction.service.retrieve_medical_terms",
            fake_retrieve_medical_terms,
        )

        results = _default_retrieve("metformin", 3, "Medication")
        assert calls == ["Medication"]
        assert len(results) == 1


# ── Engine: check_identity_protection / summarize_actions ─────────────────────

class TestCheckIdentityProtection:
    def test_no_match_returns_none(self):
        candidate = _candidate("xyz", "xyz")
        assert check_identity_protection(candidate, None) is None

    def test_match_returns_identity_protected_audit(self):
        candidate = _candidate("Metformin", "metformin")
        exact = _match("Metformin Hcl", "Medication", 1.0, "M001")
        exact["matched_via"] = "alias"
        audit = check_identity_protection(candidate, exact)
        assert audit is not None
        assert audit.action == "identity_protected"
        assert audit.identity_protected is True
        assert audit.matched_term == "Metformin Hcl"
        assert audit.matched_via == "alias"


class TestSummarizeActions:
    def test_counts_each_action(self):
        from backend.correction.models import CandidateAudit
        audit_log = [
            CandidateAudit(raw_term="a", action="corrected", similarity=0.95),
            CandidateAudit(raw_term="b", action="corrected", similarity=0.96),
            CandidateAudit(raw_term="c", action="review_required", similarity=0.95, review_required=True),
            CandidateAudit(raw_term="d", action="identity_protected", similarity=1.0, identity_protected=True),
            CandidateAudit(raw_term="e", action="flagged", similarity=0.85),
            CandidateAudit(raw_term="f", action="ignored", similarity=0.5),
        ]
        counts = summarize_actions(audit_log)
        assert counts["auto_correct_count"] == 2
        assert counts["review_required_count"] == 1
        assert counts["ambiguous_candidate_count"] == 1
        assert counts["identity_protected_count"] == 1
        assert counts["flagged_count"] == 1
        assert counts["ignored_count"] == 1


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))


# ── Engine: replacement text and margin over distinct outputs (audit G4/G5) ──

class TestIngredientAliasReplacement:
    def _combo(self, sim=0.97):
        m = _match("Lisinopril and Hydrochlorothiazide", "Medication", sim, "MED00513")
        m["replacement"] = "Lisinopril"
        m["matched_via"] = "alias"
        return m

    def test_writes_the_ingredient_not_the_combination(self):
        action, audit, corr, _ = evaluate_candidate(
            _candidate("lisinoprill", "lisinopril"), [self._combo()], CorrectionConfig()
        )
        assert action == "corrected"
        assert corr.corrected_term == "Lisinopril"
        assert audit.matched_term == "Lisinopril"

    def test_legacy_flag_reproduces_old_behaviour(self):
        cfg = CorrectionConfig(use_alias_replacement=False)
        _, _, corr, _ = evaluate_candidate(_candidate("lisinoprill", "lisinopril"), [self._combo()], cfg)
        assert corr.corrected_term == "Lisinopril and Hydrochlorothiazide"


class TestMarginOverDistinctOutputs:
    def _two_combos(self):
        a = _match("Lisinopril and Hydrochlorothiazide", "Medication", 0.96, "MED00513")
        b = _match("Valsartan and Hydrochlorothiazide", "Medication", 0.96, "MED00942")
        for m in (a, b):
            m["replacement"] = "Hydrochlorothiazide"
        return [a, b, _match("Hydralazine", "Medication", 0.70, "MED01068")]

    def test_same_output_text_is_not_ambiguous(self):
        action, audit, corr, _ = evaluate_candidate(
            _candidate("hydrochlorothyazide", "hydrochlorothiazide"), self._two_combos(), CorrectionConfig()
        )
        assert action == "corrected"
        assert corr.corrected_term == "Hydrochlorothiazide"
        assert audit.top2_term == "Hydralazine"
        assert audit.margin == pytest.approx(0.26, abs=1e-9)

    def test_legacy_margin_treats_duplicates_as_ambiguous(self):
        cfg = CorrectionConfig(margin_over_distinct_outputs=False, use_alias_replacement=False)
        action, audit, _, _ = evaluate_candidate(
            _candidate("hydrochlorothyazide", "hydrochlorothiazide"), self._two_combos(), cfg
        )
        assert action == "review_required"
        assert audit.margin == pytest.approx(0.0, abs=1e-9)

    def test_duplicate_surface_across_ids_is_not_ambiguous(self):
        matches = [_match("Edema", "Disease", 0.95, "DIS1"), _match("Edema", "Treatment", 0.95, "TRT1")]
        action, audit, _, _ = evaluate_candidate(_candidate("edemma", "edema"), matches, CorrectionConfig())
        assert action == "corrected"
        assert audit.top2_term is None
