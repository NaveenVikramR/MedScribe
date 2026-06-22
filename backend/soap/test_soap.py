"""
Unit tests for the SOAP structuring/generation module.

No live API calls — structurer/generator are mocked via dependency injection,
matching the established pattern from backend.correction.test_correction.

Run:
    python -m pytest backend/soap/test_soap.py -v
"""

from pathlib import Path

from dataclasses import asdict

from backend.soap.eval_dataset import SoapExpectedItem, load_soap_eval_cases
from backend.soap.evaluation import _fuzzy_match, _precision_recall, _section_texts, evaluate_structure
from backend.soap.generator import _find_missing_facts, _patch_missing_facts
from backend.soap.models import (
    AllergyItem,
    AssessmentItem,
    ClinicalStructure,
    ConditionItem,
    MedicationItem,
    PlanItem,
    ProcedureItem,
    SOAPNote,
    SymptomItem,
    VitalItem,
)
from backend.soap.service import generate_soap_from_transcript

SEED_DATASET_PATH = Path(__file__).parents[2] / "eval_data" / "soap_seed_dataset.json"


# ── Models ──────────────────────────────────────────────────────────────────

class TestModels:
    def test_clinical_structure_defaults_to_empty(self):
        s = ClinicalStructure()
        assert s.medications == []
        assert s.conditions == []
        assert s.vitals == []

    def test_medication_item_optional_fields(self):
        m = MedicationItem(name="Metformin")
        assert m.dosage is None
        assert m.frequency is None


# ── Evaluation helpers ──────────────────────────────────────────────────────

class TestFuzzyMatch:
    def test_exact_match(self):
        assert _fuzzy_match("Metformin", "metformin")

    def test_substring_match(self):
        assert _fuzzy_match("hypertension", "history of hypertension")
        assert _fuzzy_match("history of hypertension", "hypertension")

    def test_no_match(self):
        assert not _fuzzy_match("Metformin", "Amlodipine")

    def test_empty_strings_no_match(self):
        assert not _fuzzy_match("", "Metformin")


class TestSectionTexts:
    def test_medications_use_name(self):
        s = ClinicalStructure(medications=[MedicationItem(name="Metformin")])
        assert _section_texts(s, "medications") == ["Metformin"]

    def test_allergies_use_allergen(self):
        s = ClinicalStructure(allergies=[AllergyItem(allergen="Penicillin")])
        assert _section_texts(s, "allergies") == ["Penicillin"]

    def test_text_items_use_text_field(self):
        s = ClinicalStructure(plan_items=[PlanItem(text="Order CBC")])
        assert _section_texts(s, "plan_items") == ["Order CBC"]

    def test_vitals_combine_name_and_value(self):
        s = ClinicalStructure(vitals=[VitalItem(name="Blood Pressure", value="140/90")])
        assert _section_texts(s, "vitals") == ["Blood Pressure 140/90"]


class TestPrecisionRecall:
    def test_perfect_match(self):
        p, r = _precision_recall(["Metformin"], ["Metformin"])
        assert p == 1.0
        assert r == 1.0

    def test_partial_recall(self):
        p, r = _precision_recall(["Metformin"], ["Metformin", "Amlodipine"])
        assert p == 1.0
        assert r == 0.5

    def test_spurious_output_hurts_precision_not_recall(self):
        p, r = _precision_recall(["Metformin", "Hallucinated Drug"], ["Metformin"])
        assert p == 0.5
        assert r == 1.0

    def test_no_expected_items_returns_nan(self):
        p, r = _precision_recall(["Metformin"], [])
        assert p != p  # NaN


class TestEvaluateStructure:
    def test_perfect_structure_scores_well(self):
        transcript = "Patient takes Metformin for diabetes."
        structure = ClinicalStructure(
            medications=[MedicationItem(name="Metformin")],
            conditions=[ConditionItem(name="diabetes")],
        )
        expected = [
            SoapExpectedItem(section="medications", value="Metformin"),
            SoapExpectedItem(section="conditions", value="diabetes"),
        ]
        metrics = evaluate_structure(structure, expected, transcript)
        assert metrics.medication_precision == 1.0
        assert metrics.medication_recall == 1.0
        assert metrics.condition_precision == 1.0
        assert metrics.condition_recall == 1.0
        assert metrics.section_completeness == 1.0
        assert metrics.hallucination_rate == 0.0
        assert metrics.missing_information_rate == 0.0

    def test_hallucinated_item_detected(self):
        transcript = "Patient takes Metformin."
        structure = ClinicalStructure(
            medications=[MedicationItem(name="Metformin"), MedicationItem(name="Insulin")],
        )
        expected = [SoapExpectedItem(section="medications", value="Metformin")]
        metrics = evaluate_structure(structure, expected, transcript)
        # "Insulin" is not grounded in the transcript at all
        assert metrics.hallucination_rate == 0.5

    def test_missing_item_detected(self):
        transcript = "Patient takes Metformin and Amlodipine."
        structure = ClinicalStructure(medications=[MedicationItem(name="Metformin")])
        expected = [
            SoapExpectedItem(section="medications", value="Metformin"),
            SoapExpectedItem(section="medications", value="Amlodipine"),
        ]
        metrics = evaluate_structure(structure, expected, transcript)
        assert metrics.missing_information_rate == 0.5
        assert metrics.section_completeness == 1.0  # at least one med was found

    def test_empty_expected_section_excluded_from_completeness(self):
        transcript = "Patient takes Metformin."
        structure = ClinicalStructure(medications=[MedicationItem(name="Metformin")])
        expected = [SoapExpectedItem(section="medications", value="Metformin")]
        # No conditions/procedures/etc expected at all — completeness should
        # only be evaluated over the one section that has expected content.
        metrics = evaluate_structure(structure, expected, transcript)
        assert metrics.section_completeness == 1.0

    def test_completely_missed_section(self):
        transcript = "Patient takes Metformin."
        structure = ClinicalStructure()  # nothing extracted at all
        expected = [SoapExpectedItem(section="medications", value="Metformin")]
        metrics = evaluate_structure(structure, expected, transcript)
        assert metrics.section_completeness == 0.0
        assert metrics.missing_information_rate == 1.0


# ── Service (mocked) ────────────────────────────────────────────────────────

# ── Completeness check (the SOAP fact-dropping fix) ─────────────────────────

class TestFindMissingFacts:
    def test_detects_missing_medication(self):
        structure = asdict(ClinicalStructure(medications=[MedicationItem(name="Tiotropium")]))
        note = {"subjective": "Patient reports cough.", "objective": "", "assessment": "", "plan": ""}
        missing = _find_missing_facts(structure, note)
        assert missing == {"subjective": ["Tiotropium"]}

    def test_present_fact_not_flagged(self):
        structure = asdict(ClinicalStructure(medications=[MedicationItem(name="Metformin")]))
        note = {"subjective": "Patient takes Metformin.", "objective": "", "assessment": "", "plan": ""}
        missing = _find_missing_facts(structure, note)
        assert missing == {}

    def test_multiple_missing_across_sections(self):
        structure = asdict(ClinicalStructure(
            medications=[MedicationItem(name="Albuterol")],
            plan_items=[PlanItem(text="Follow up in 2 weeks")],
        ))
        note = {"subjective": "Nothing relevant.", "objective": "", "assessment": "", "plan": "Continue care."}
        missing = _find_missing_facts(structure, note)
        assert missing == {"subjective": ["Albuterol"], "plan": ["Follow up in 2 weeks"]}

    def test_empty_structure_section_not_flagged(self):
        structure = asdict(ClinicalStructure())
        note = {"subjective": "", "objective": "", "assessment": "", "plan": ""}
        assert _find_missing_facts(structure, note) == {}


class TestPatchMissingFacts:
    def test_appends_addendum_to_correct_section(self):
        note = {"subjective": "Patient stable.", "objective": "", "assessment": "", "plan": ""}
        patched = _patch_missing_facts(note, {"subjective": ["Tiotropium", "Albuterol"]})
        assert "Tiotropium" in patched["subjective"]
        assert "Albuterol" in patched["subjective"]
        assert "Patient stable." in patched["subjective"]

    def test_no_missing_facts_leaves_note_unchanged(self):
        note = {"subjective": "Patient stable.", "objective": "", "assessment": "", "plan": ""}
        assert _patch_missing_facts(note, {}) == note


class TestGenerateSoapFromTranscript:
    def test_orchestrates_structure_then_generate(self):
        captured = {}

        def fake_structure(transcript: str) -> ClinicalStructure:
            captured["transcript"] = transcript
            return ClinicalStructure(medications=[MedicationItem(name="Metformin")])

        def fake_generate(structure: ClinicalStructure) -> SOAPNote:
            captured["structure"] = structure
            return SOAPNote(
                subjective="Patient reports taking Metformin.",
                objective="", assessment="", plan="",
                structured_source=structure,
            )

        note = generate_soap_from_transcript(
            "Patient takes Metformin.",
            _structure_fn=fake_structure,
            _generate_fn=fake_generate,
        )

        assert captured["transcript"] == "Patient takes Metformin."
        assert captured["structure"].medications[0].name == "Metformin"
        assert "Metformin" in note.subjective


# ── Eval dataset loader (smoke test of the actual seed file) ───────────────

class TestLoadSoapEvalCases:
    def test_loads_real_seed_dataset(self):
        cases = load_soap_eval_cases(SEED_DATASET_PATH)
        assert len(cases) == 2
        assert cases[0].case_id == "soap_case_0001_cardiac_workup"
        assert any(i.section == "medications" and i.value == "Metformin" for i in cases[0].expected_items)
        assert cases[1].case_id == "soap_case_0002_simple_visit"
