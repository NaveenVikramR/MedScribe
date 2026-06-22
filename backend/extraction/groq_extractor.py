"""
GroqExtractor — thin adapter wrapping the existing production extractor
(backend.correction.extractor) behind the common Extractor interface.

Does not modify or duplicate the production logic — delegates directly.
"""

from backend.correction.extractor import extract_medical_candidates
from backend.correction.models import ExtractionCandidate
from backend.extraction.extractor_interface import Extractor


class GroqExtractor(Extractor):
    name = "groq"

    def __init__(self, model: str | None = None):
        self._model_kwargs = {"model": model} if model else {}

    def extract(self, transcript: str) -> list[ExtractionCandidate]:
        return extract_medical_candidates(transcript, **self._model_kwargs)
