"""
Unit tests for the extractor A/B comparison module.

The NER pipeline is monkeypatched — no model download required for these tests.
"""

import json

import backend.extraction.experimental.medical_ner_extractor as ner_module
from backend.correction.models import CandidateAudit
from backend.extraction.audit_log import entry_as_json
from backend.extraction.config import get_extractor
from backend.extraction.groq_extractor import GroqExtractor
from backend.extraction.experimental.medical_ner_extractor import MedicalNERExtractor


class _FakeNerPipeline:
    def __init__(self, entities):
        self._entities = entities

    def __call__(self, text):
        return self._entities


class TestMedicalNERExtractor:
    def test_filters_to_known_categories(self, monkeypatch):
        fake_entities = [
            {"entity_group": "MEDICATION", "word": "metformin", "score": 0.95},
            {"entity_group": "DOSAGE", "word": "500 milligrams", "score": 0.9},
            {"entity_group": "FREQUENCY", "word": "twice daily", "score": 0.9},
        ]
        monkeypatch.setattr(
            ner_module, "_get_pipeline", lambda model: _FakeNerPipeline(fake_entities)
        )
        extractor = MedicalNERExtractor()
        results = extractor.extract("Patient takes metformin 500 milligrams twice daily.")
        assert len(results) == 1
        assert results[0].raw_term == "metformin"
        assert results[0].category == "medication"

    def test_discards_non_verbatim_span(self, monkeypatch):
        fake_entities = [
            {"entity_group": "MEDICATION", "word": "metformin", "score": 0.95},
        ]
        monkeypatch.setattr(
            ner_module, "_get_pipeline", lambda model: _FakeNerPipeline(fake_entities)
        )
        extractor = MedicalNERExtractor()
        results = extractor.extract("Patient takes metaformin daily.")  # different spelling
        assert results == []

    def test_normalized_term_is_just_lowercased_raw(self, monkeypatch):
        fake_entities = [
            {"entity_group": "DISEASE_DISORDER", "word": "Hypertension", "score": 0.92},
        ]
        monkeypatch.setattr(
            ner_module, "_get_pipeline", lambda model: _FakeNerPipeline(fake_entities)
        )
        extractor = MedicalNERExtractor()
        results = extractor.extract("Patient has Hypertension.")
        assert results[0].normalized_term == "hypertension"
        assert results[0].category == "disease"

    def test_min_score_filtering(self, monkeypatch):
        fake_entities = [
            {"entity_group": "MEDICATION", "word": "amlotyping", "score": 0.30},
        ]
        monkeypatch.setattr(
            ner_module, "_get_pipeline", lambda model: _FakeNerPipeline(fake_entities)
        )
        extractor = MedicalNERExtractor(min_score=0.5)
        results = extractor.extract("Patient takes amlotyping.")
        assert results == []

    def test_empty_transcript(self):
        extractor = MedicalNERExtractor()
        assert extractor.extract("") == []


class TestExtractorConfig:
    def test_get_groq_extractor(self):
        extractor = get_extractor("groq")
        assert isinstance(extractor, GroqExtractor)
        assert extractor.name == "groq"

    def test_get_medical_ner_extractor(self):
        extractor = get_extractor("medical_ner")
        assert isinstance(extractor, MedicalNERExtractor)
        assert extractor.name == "medical_ner"

    def test_unknown_backend_raises(self):
        try:
            get_extractor("nonexistent")
            assert False, "should have raised"
        except ValueError:
            pass

    def test_env_var_default(self, monkeypatch):
        monkeypatch.setenv("EXTRACTOR_BACKEND", "medical_ner")
        extractor = get_extractor()
        assert isinstance(extractor, MedicalNERExtractor)


class TestAuditLogJson:
    def test_entry_as_json_shape(self):
        audit = CandidateAudit(
            raw_term="metform in",
            action="corrected",
            similarity=0.96,
            matched_term="Metformin Hcl",
            category="Medication",
            normalized_term="metformin",
            confidence=0.9,
        )
        rendered = json.loads(entry_as_json("groq", audit))
        assert rendered == {
            "extractor": "groq",
            "raw_term": "metform in",
            "normalized_term": "metformin",
            "found_verbatim": True,
            "retrieved_candidate": "Metformin Hcl",
            "matched_via": None,
            "score": 0.96,
            "accepted": True,
            "review_required": False,
            "identity_protected": False,
            "model": None,
        }

    def test_accepted_false_when_not_corrected(self):
        audit = CandidateAudit(
            raw_term="xyz", action="ignored", similarity=0.3,
        )
        rendered = json.loads(entry_as_json("medical_ner", audit))
        assert rendered["accepted"] is False
