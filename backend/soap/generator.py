"""
SOAP note generator — consumes the structured ClinicalStructure, not raw
free text, to produce a Subjective/Objective/Assessment/Plan note.

Grounding generation in structured data rather than the raw transcript
narrows the model's job to "phrase these known facts," not "recall facts
from an unstructured narrative" — the latter is where hallucination risk
concentrates. The structured data was already extracted (and can already be
checked for grounding against the transcript, see backend.soap.evaluation)
before generation ever runs.

Completeness enforcement: the prompt alone does not guarantee every
structured fact survives into the prose (confirmed via the 25-case corpus
benchmark — 5/5 fact-dropping instances traced to generation, not
structuring). Rather than trust the prompt alone, _find_missing_facts()
checks the generated text against the structure deterministically and
appends anything missing — the same "LLM proposes, code verifies" pattern
already used for verbatim grounding in backend.correction.extractor.
"""

import json
import logging
import os
from dataclasses import asdict

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # the SDK is imported lazily so local-only installs do not need it
    from groq import Groq

from backend.privacy.config import ensure_network_allowed, prepare_outbound

from backend.soap.models import ClinicalStructure, SOAPNote

log = logging.getLogger(__name__)

# llama-3.3-70b-versatile (the original default) was retired by Groq; see docs/RESULTS.md §9.
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

_SYSTEM_PROMPT = """You are a clinical documentation assistant writing a SOAP \
note. You will be given a JSON object containing ONLY the clinical facts \
extracted from a patient visit — medications, conditions, procedures, \
symptoms, allergies, vitals, assessment items, and plan items.

Write a SOAP note using ONLY the facts in the JSON. Do not add any \
medication, condition, finding, or plan item that is not present in the \
input. Do not infer additional diagnoses or recommend tests not listed in
plan_items. If a section's input list is empty, write a brief statement
that nothing was documented for that section rather than inventing content.

CRITICAL — completeness: every single item in every list (every medication,
every condition, every allergy, every procedure, every symptom, every vital)
MUST be explicitly named in the note. Do not summarize, condense, or omit
any item for brevity, even if the list is long. A clinician reading the note
must be able to recover every input fact from the text alone.

Respond with ONLY a JSON object of this exact shape:
{"subjective": "...", "objective": "...", "assessment": "...", "plan": "..."}
Each value is a plain-text paragraph (or short list) for that SOAP section.
No markdown, no commentary, no code fences.
"""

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


def _fuzzy_match(a: str, b: str) -> bool:
    a, b = a.lower().strip(), b.lower().strip()
    if not a or not b:
        return False
    return a == b or a in b or b in a


# Which SOAP section each ClinicalStructure section's facts most naturally belong in.
_SECTION_TO_SOAP = {
    "medications": "subjective",
    "conditions": "subjective",
    "allergies": "subjective",
    "symptoms": "subjective",
    "procedures": "objective",
    "vitals": "objective",
    "assessment_items": "assessment",
    "plan_items": "plan",
}


def _item_text(section: str, item: dict) -> str:
    if section == "allergies":
        return item.get("allergen", "")
    if section in ("assessment_items", "plan_items"):
        return item.get("text", "")
    if section == "vitals":
        return f"{item.get('name', '')} {item.get('value', '')}".strip()
    return item.get("name", "")


def _find_missing_facts(structure_dict: dict, note: dict) -> dict[str, list[str]]:
    """Returns {soap_section: [missing fact texts]} for every structured item
    not found (fuzzy, bidirectional) anywhere in its corresponding SOAP section."""
    missing: dict[str, list[str]] = {}
    for struct_section, soap_section in _SECTION_TO_SOAP.items():
        items = structure_dict.get(struct_section, [])
        if not items:
            continue
        soap_text = note.get(soap_section, "")
        for item in items:
            text = _item_text(struct_section, item)
            if text and not _fuzzy_match(text, soap_text):
                missing.setdefault(soap_section, []).append(text)
    return missing


def _patch_missing_facts(note: dict, missing: dict[str, list[str]]) -> dict:
    """Appends a clearly-labeled addendum for anything the LLM dropped,
    so a fact is never silently lost even if generation under-includes it."""
    patched = dict(note)
    for soap_section, texts in missing.items():
        addendum = f" Additionally documented: {', '.join(texts)}."
        patched[soap_section] = (patched.get(soap_section, "") or "").rstrip() + addendum
        log.warning("SOAP generation dropped %d fact(s) from %s; patched in.", len(texts), soap_section)
    return patched


def generate_soap_note(
    structure: ClinicalStructure,
    *,
    model: str = DEFAULT_MODEL,
) -> SOAPNote:
    client = _get_client()

    structure_dict = asdict(structure)
    structure_json = json.dumps(structure_dict, indent=2)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prepare_outbound(structure_json, "groq")},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )

    raw_content = (response.choices[0].message.content or "").strip()
    if not raw_content:
        log.warning("Groq returned no content for SOAP generation.")
        return SOAPNote(subjective="", objective="", assessment="", plan="", structured_source=structure)

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        log.error("Failed to parse SOAP generation response (%d chars).", len(raw_content))
        raise ValueError("Groq returned invalid SOAP JSON") from exc

    note = {
        "subjective": parsed.get("subjective", ""),
        "objective": parsed.get("objective", ""),
        "assessment": parsed.get("assessment", ""),
        "plan": parsed.get("plan", ""),
    }

    missing = _find_missing_facts(structure_dict, note)
    if missing:
        note = _patch_missing_facts(note, missing)

    return SOAPNote(
        subjective=note["subjective"],
        objective=note["objective"],
        assessment=note["assessment"],
        plan=note["plan"],
        structured_source=structure,
        generator_model=model,
    )
