"""
LLM-based medical term extraction using the Groq API (cloud, OpenAI-compatible).

Switched from Ollama to Groq: a local 7B model (qwen2.5:7b) had unreliable
instruction-following — it over-extracted dosage/frequency phrases as
candidates and occasionally mis-copied raw_term spans — and prompt tuning
alone didn't fix it (confirmed via the eval framework's baseline diff, which
caught a regression rather than an improvement). Groq runs much larger
models (e.g. gpt-oss-120b) at low latency via a cloud API, trading the
offline property for higher extraction reliability.

Returns a structured candidate per medical term found:
  raw_term         - verbatim span as it appears in the transcript
  normalized_term  - the model's best guess at the canonical term (search key only)
  category         - "medication" | "disease" | "treatment" | "unknown"
  confidence       - the model's self-assessed confidence, 0.0-1.0

RAG remains the final authority — normalized_term is never inserted into the
transcript directly, only used to query the verified medical dictionary.
"""

import json
import logging
import os
import re

import pydantic
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # the SDK is imported lazily so local-only installs do not need it
    from groq import Groq

from backend.correction.models import ExtractionCandidate
from backend.privacy.config import ensure_network_allowed, prepare_outbound

log = logging.getLogger(__name__)

_VALID_CATEGORIES = {"medication", "disease", "treatment", "unknown"}

# llama-3.3-70b-versatile (the original default) was retired by Groq; see docs/RESULTS.md §9.
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

_SYSTEM_PROMPT = """You are a clinical ASR-error correction assistant. For each \
medical term in the transcript — even if garbled, split across words, or \
misspelled by speech recognition — output an object with:

- raw_term: the exact text as it appears in the transcript, copied verbatim \
character-for-character (including any spacing errors). This must be an exact \
substring of the input — do not clean it up. Capture ONLY the term itself —
never include surrounding dosage, frequency, duration, or quantity words.
- normalized_term: your best guess at the canonical medical term, lowercase, \
correctly spelled. If you do not recognize the term at all, keep it close to \
the raw spelling rather than substituting a different, unrelated term you do \
recognize.
- category: one of "medication", "disease", "treatment", or "unknown" if you're \
not sure.
- confidence: 0.0-1.0, using this rubric — 0.9+: well-known term, little \
ambiguity; 0.6-0.89: plausible guess with some uncertainty; below 0.6: low \
confidence, mostly guessing from sound.

Do NOT extract dosages, strengths, frequencies, durations, units, or quantities \
as candidates on their own — these are not medical terms. Examples of things to \
NEVER extract: "500 milligrams", "twice daily", "ten milligrams", "once daily", \
"last year", "20 mg". Only extract drug names, disease/condition names, \
procedures/treatments, and medical abbreviations.

Always output a guess, even at low confidence — never omit a term just because \
it's badly garbled. If no medical terms are present, return an empty list.

Respond with ONLY a JSON object of the exact shape:
{"candidates": [{"raw_term": "...", "normalized_term": "...", "category": "...", "confidence": 0.0}]}
No markdown, no commentary, no code fences.
"""

_client: "Groq | None" = None


class _CandidateSchema(pydantic.BaseModel):
    raw_term: str
    normalized_term: str
    category: str
    confidence: float


class _ExtractionSchema(pydantic.BaseModel):
    candidates: list[_CandidateSchema]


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
    """Remove markdown ```json ... ``` wrappers some models add anyway."""
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        return match.group(1).strip()
    return text


def _postprocess_candidates(
    transcript: str,
    raw_candidates: list[_CandidateSchema],
    model: str = "",
) -> list[ExtractionCandidate]:
    """
    Validate and normalize the model's raw output.

    - Discards candidates whose raw_term is not a verbatim substring of the
      transcript (the model "cleaned up" the span instead of copying it,
      which would break the downstream regex replacement).
    - Deduplicates by raw_term (case-insensitive).
    - Clamps confidence to [0, 1] and normalizes category to a known value.
    """
    transcript_lower = transcript.lower()
    seen: set[str] = set()
    results: list[ExtractionCandidate] = []

    for c in raw_candidates:
        raw = c.raw_term.strip()
        if not raw:
            continue
        if raw.lower() not in transcript_lower:
            log.warning("Discarding a candidate not found verbatim in the transcript (%d chars).", len(raw))
            continue

        key = raw.lower()
        if key in seen:
            continue
        seen.add(key)

        category = c.category.strip().lower()
        if category not in _VALID_CATEGORIES:
            category = "unknown"

        results.append(
            ExtractionCandidate(
                raw_term=raw,
                normalized_term=c.normalized_term.strip().lower(),
                category=category,
                confidence=max(0.0, min(1.0, c.confidence)),
                model=model or None,
            )
        )

    return results


def extract_medical_candidates(
    transcript: str,
    *,
    model: str = DEFAULT_MODEL,
) -> list[ExtractionCandidate]:
    """
    Call Groq to extract structured medical candidates from a raw transcript.

    Returns a deduplicated, validated list of ExtractionCandidate objects.
    """
    if not transcript.strip():
        return []

    client = _get_client()
    # Identifiers are redacted before the text leaves the process. Candidates
    # are still validated against the ORIGINAL transcript below, so a span
    # that touches a placeholder is simply discarded.
    outbound = prepare_outbound(transcript, "groq")

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Extract medical candidate terms from this transcript:\n\n"
                    + outbound
                ),
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )

    raw_content = (response.choices[0].message.content or "").strip()
    if not raw_content:
        log.warning("Groq returned no content for transcript extraction.")
        return []

    text_content = _strip_code_fence(raw_content)

    try:
        parsed = _ExtractionSchema.model_validate_json(text_content)
    except (pydantic.ValidationError, json.JSONDecodeError) as exc:
        # Never log or raise with the response text: it can echo the transcript.
        log.error("Failed to parse Groq structured response (%s, %d chars).", type(exc).__name__, len(text_content))
        raise ValueError("Groq returned a response that does not match the extraction schema") from exc

    results = _postprocess_candidates(transcript, parsed.candidates, model=model)
    log.info("Extracted %d validated candidate(s) from transcript.", len(results))
    return results
