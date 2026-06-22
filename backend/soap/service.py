"""
SOAP generation orchestration: corrected_transcript -> ClinicalStructure -> SOAPNote.

Both stages are dependency-injectable for testing without live API calls,
matching the pattern already established in backend.correction.service.
"""

from typing import Callable

from backend.soap.generator import generate_soap_note
from backend.soap.models import ClinicalStructure, SOAPNote
from backend.soap.structurer import structure_transcript

StructureFn = Callable[[str], ClinicalStructure]
GenerateFn = Callable[[ClinicalStructure], SOAPNote]


def generate_soap_from_transcript(
    corrected_transcript: str,
    *,
    _structure_fn: StructureFn | None = None,
    _generate_fn: GenerateFn | None = None,
) -> SOAPNote:
    structure_fn = _structure_fn or structure_transcript
    generate_fn = _generate_fn or generate_soap_note

    structure = structure_fn(corrected_transcript)
    return generate_fn(structure)
