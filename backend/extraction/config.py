"""
Extractor selection via configuration — switch backends without code changes.

Usage:
    from backend.extraction.config import get_extractor
    extractor = get_extractor()              # reads EXTRACTOR_BACKEND env var
    extractor = get_extractor("medical_ner")  # explicit override
"""

import os

from backend.extraction.extractor_interface import Extractor
from backend.extraction.groq_extractor import GroqExtractor
from backend.extraction.experimental.medical_ner_extractor import MedicalNERExtractor

_REGISTRY = {
    "groq": GroqExtractor,
    "medical_ner": MedicalNERExtractor,
}


def get_extractor(name: str | None = None) -> Extractor:
    name = name or os.getenv("EXTRACTOR_BACKEND", "groq")
    cls = _REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"Unknown extractor backend: {name!r}. Options: {list(_REGISTRY)}")
    return cls()
