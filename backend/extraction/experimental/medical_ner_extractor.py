"""
MedicalNERExtractor — extraction backend using a dedicated clinical NER
transformer model (Clinical-AI-Apollo/Medical-NER, DeBERTa-based) instead
of an LLM.

Feasibility note: Med7 and SciSpacy (the two options most directly aimed at
medication extraction) could NOT be installed in this environment — both
require spaCy versions with no Python 3.14 wheels, and building from source
requires Microsoft C++ Build Tools, which are not installed. This model was
selected because it runs via `transformers`, which is already a project
dependency (used for embeddings) and requires no additional system tooling.

Known limitation vs. the LLM-based extractor: this model only locates spans
and labels them — it has no spelling-correction/normalization capability.
`normalized_term` is therefore just the lowercased raw span, not a guess at
the canonical spelling. RAG must do all the work of matching it.
"""

import logging

from backend.correction.models import ExtractionCandidate
from backend.extraction.extractor_interface import Extractor

log = logging.getLogger(__name__)

DEFAULT_MODEL = "Clinical-AI-Apollo/Medical-NER"

# Entity labels relevant to our category taxonomy. Everything else the model
# can tag (DOSAGE, FREQUENCY, DURATION, ADMINISTRATION, AGE, DATE, LAB_VALUE,
# SEVERITY, etc.) is deliberately excluded — these are not medical terms in
# our schema, and filtering them out here is what fixes the dosage/frequency
# over-extraction problem seen with the LLM-based extractors.
_LABEL_TO_CATEGORY = {
    "MEDICATION": "medication",
    "DISEASE_DISORDER": "disease",
    "SIGN_SYMPTOM": "disease",
    "THERAPEUTIC_PROCEDURE": "treatment",
    "DIAGNOSTIC_PROCEDURE": "treatment",
}

_pipeline_cache: dict | None = None


def _get_pipeline(model: str):
    global _pipeline_cache
    if _pipeline_cache is None or _pipeline_cache.get("model") != model:
        from transformers import pipeline  # lazy: heavy optional dependency

        log.info("Loading NER model '%s'…", model)
        ner = pipeline(
            "token-classification",
            model=model,
            aggregation_strategy="simple",
        )
        _pipeline_cache = {"model": model, "pipeline": ner}
    return _pipeline_cache["pipeline"]


class MedicalNERExtractor(Extractor):
    name = "medical_ner"

    def __init__(self, model: str = DEFAULT_MODEL, min_score: float = 0.0):
        self.model = model
        self.min_score = min_score  # caller-tunable; defaults to no filtering

    def extract(self, transcript: str) -> list[ExtractionCandidate]:
        if not transcript.strip():
            return []

        ner = _get_pipeline(self.model)
        entities = ner(transcript)

        transcript_lower = transcript.lower()
        seen: set[str] = set()
        results: list[ExtractionCandidate] = []

        for ent in entities:
            label = ent["entity_group"]
            category = _LABEL_TO_CATEGORY.get(label)
            if category is None:
                continue  # not in our taxonomy (dosage/frequency/etc.) — skip

            if ent["score"] < self.min_score:
                continue

            raw = ent["word"].strip()
            if not raw or raw.lower() not in transcript_lower:
                log.warning(
                    "Discarding NER candidate %r — not found verbatim in transcript.", raw
                )
                continue

            key = raw.lower()
            if key in seen:
                continue
            seen.add(key)

            results.append(
                ExtractionCandidate(
                    raw_term=raw,
                    normalized_term=raw.lower(),  # no normalization capability
                    category=category,
                    confidence=float(ent["score"]),
                )
            )

        log.info("Extracted %d validated NER candidate(s) from transcript.", len(results))
        return results
