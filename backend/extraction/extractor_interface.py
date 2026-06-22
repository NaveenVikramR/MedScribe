"""
Common interface for swappable extraction backends.

Note on the return type: the task spec sketched `extract() -> list[str]`,
but the existing production pipeline (`backend.correction.service.correct_transcript`)
requires `list[ExtractionCandidate]` — raw_term, normalized_term, category,
confidence — to drive RAG retrieval, category-scoped soft filtering, and the
similarity/confidence AND-gate decision. A bare `list[str]` would silently
break requirement #3 ("reuse the existing retrieval and correction pipeline
unchanged"), so this interface returns `list[ExtractionCandidate]` instead.
"""

from abc import ABC, abstractmethod

from backend.correction.models import ExtractionCandidate


class Extractor(ABC):
    """Common contract for every extraction backend (Groq, Medical NER, ...)."""

    name: str = "unknown"

    @abstractmethod
    def extract(self, transcript: str) -> list[ExtractionCandidate]:
        """Extract medical term candidates from a raw transcript."""
        raise NotImplementedError
