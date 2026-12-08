"""
Structuring stage: converts a (already term-corrected) transcript into the
ClinicalStructure schema using Groq.

This is a broader extraction than the term-level correction extractor in
backend.correction.extractor — it captures the full clinical narrative
(medications, conditions, procedures, symptoms, allergies, vitals, and
assessment/plan reasoning), not just misspelled medical terms. It runs AFTER
correction, so medication/condition names are already canonical by the time
they reach this stage.
"""

import json
import logging
import os
import re

import pydantic
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # the SDK is imported lazily so local-only installs do not need it
    from groq import Groq

from backend.privacy.config import ensure_network_allowed, prepare_outbound

from backend.soap.models import (
    AllergyItem,
    AssessmentItem,
    ClinicalStructure,
    ConditionItem,
    MedicationItem,
    PlanItem,
    ProcedureItem,
    SymptomItem,
    VitalItem,
)

log = logging.getLogger(__name__)

# llama-3.3-70b-versatile (the original default) was retired by Groq; see docs/RESULTS.md §9.
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

_SYSTEM_PROMPT = """You are a clinical documentation assistant. Read the \
doctor-patient conversation transcript below and extract ONLY the \
information explicitly stated in it into structured sections.

Sections:
- medications: name, dosage, frequency, route (each field null if not stated)
- conditions: name, status ("active", "historical", or "family_history")
- procedures: name, timing, status ("completed", "planned", or "ordered")
- symptoms: name, duration, severity (each field null if not stated)
- allergies: allergen, reaction
- vitals: name, value, unit
- assessment_items: text — short statements of clinical reasoning/differential
  actually discussed (e.g. "evaluate for ischemic heart disease given risk
  factors"), not your own diagnosis
- plan_items: text — concrete next steps actually stated (tests ordered,
  follow-up, treatment changes)

CRITICAL — do not hallucinate: every item must be traceable to something
explicitly said in the transcript. If a section has nothing, return an empty
list for it. Do not infer medications, conditions, or vitals that were not
mentioned, even if they seem clinically likely.

Respond with ONLY a JSON object matching the schema above. No markdown, no
commentary, no code fences.
"""


class _MedicationSchema(pydantic.BaseModel):
    name: str
    dosage: str | None = None
    frequency: str | None = None
    route: str | None = None


class _ConditionSchema(pydantic.BaseModel):
    name: str
    status: str = "active"


class _ProcedureSchema(pydantic.BaseModel):
    name: str
    timing: str | None = None
    status: str = "completed"


class _SymptomSchema(pydantic.BaseModel):
    name: str
    duration: str | None = None
    severity: str | None = None


class _AllergySchema(pydantic.BaseModel):
    allergen: str
    reaction: str | None = None


class _VitalSchema(pydantic.BaseModel):
    name: str
    value: str
    unit: str | None = None


class _TextItemSchema(pydantic.BaseModel):
    text: str


class _ClinicalStructureSchema(pydantic.BaseModel):
    medications: list[_MedicationSchema] = []
    conditions: list[_ConditionSchema] = []
    procedures: list[_ProcedureSchema] = []
    symptoms: list[_SymptomSchema] = []
    allergies: list[_AllergySchema] = []
    vitals: list[_VitalSchema] = []
    assessment_items: list[_TextItemSchema] = []
    plan_items: list[_TextItemSchema] = []


_client: "Groq | None" = None


def _get_client() -> "Groq":
    global _client
    ensure_network_allowed("groq")
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set in environment.")
        from groq import Groq

        _client = Groq(api_key=api_key)
    return _client


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    return match.group(1).strip() if match else text


def structure_transcript(
    corrected_transcript: str,
    *,
    model: str = DEFAULT_MODEL,
) -> ClinicalStructure:
    """Extract the structured clinical schema from a corrected transcript."""
    if not corrected_transcript.strip():
        return ClinicalStructure()

    client = _get_client()

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prepare_outbound(corrected_transcript, "groq")},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )

    raw_content = (response.choices[0].message.content or "").strip()
    if not raw_content:
        log.warning("Groq returned no content for transcript structuring.")
        return ClinicalStructure()

    text_content = _strip_code_fence(raw_content)

    try:
        raw_dict = json.loads(text_content)
    except json.JSONDecodeError as exc:
        log.error("Failed to parse structuring response as JSON (%d chars).", len(text_content))
        raise ValueError("Groq returned a non-JSON structure") from exc

    # Models sometimes simplify {"text": "..."} items to bare strings despite
    # the schema — normalize before validation rather than failing on a
    # cosmetic deviation that doesn't actually lose any information.
    for section in ("assessment_items", "plan_items"):
        raw_dict[section] = [
            {"text": item} if isinstance(item, str) else item
            for item in raw_dict.get(section, [])
        ]

    try:
        parsed = _ClinicalStructureSchema.model_validate(raw_dict)
    except pydantic.ValidationError as exc:
        log.error("Failed to validate structuring response (%d error(s)).", exc.error_count())
        raise ValueError("Groq returned an invalid structure schema") from exc

    structure = ClinicalStructure(
        medications=[MedicationItem(**m.model_dump()) for m in parsed.medications],
        conditions=[ConditionItem(**c.model_dump()) for c in parsed.conditions],
        procedures=[ProcedureItem(**p.model_dump()) for p in parsed.procedures],
        symptoms=[SymptomItem(**s.model_dump()) for s in parsed.symptoms],
        allergies=[AllergyItem(**a.model_dump()) for a in parsed.allergies],
        vitals=[VitalItem(**v.model_dump()) for v in parsed.vitals],
        assessment_items=[AssessmentItem(text=t.text) for t in parsed.assessment_items],
        plan_items=[PlanItem(text=t.text) for t in parsed.plan_items],
        model=model,
    )

    log.info(
        "Structured transcript: %d meds, %d conditions, %d procedures, %d symptoms, "
        "%d allergies, %d vitals, %d assessment, %d plan items.",
        len(structure.medications), len(structure.conditions), len(structure.procedures),
        len(structure.symptoms), len(structure.allergies), len(structure.vitals),
        len(structure.assessment_items), len(structure.plan_items),
    )
    return structure
