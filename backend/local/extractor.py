"""
Offline, rule-based candidate extractor (no LLM, no network).

It finds spans that look like dictionary terms (token windows of up to 5 words
whose best trigram similarity clears EXTRACT_FLOOR), and returns them in the
same ExtractionCandidate shape as the Groq extractor.

`confidence` here is NOT an LLM self-assessment. It is a heuristic score of
how strongly the *context* says "this span is a medical term":
a dose follows it, it sits in a numbered medication list, or it follows
"treated for", "history of" or "allergies". It is deliberately computed without
looking at the retrieval similarity, so the confidence gate carries
independent information. Whether it actually helps is measured, not assumed
(see docs/RESULTS.md, ablations).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.correction.models import ExtractionCandidate
from backend.local.retriever import get_index

MODEL_ID = "local-rules-v1"
EXTRACT_FLOOR = 0.45   # minimum trigram similarity for a window to become a candidate
MAX_WINDOW = 5

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")
_NUM = re.compile(r"^\d+(?:\.\d+)?$")

# Words that can never start or end a term window: function words, dose units,
# frequencies, speaker labels. The Groq extractor's prompt gives the same rule
# ("do not extract dosages, frequencies ...").
SKIP = set("""
a an and the of to in on for with at by from or but if so as is are was were be been am i you he she
it we they me my your our their this that these those what which who how any no not yes do does did
have has had will would can could should may might also just then than there here now right okay ok
take takes taking took start started continue continued stop stopped keep kept
mg mcg g ml units unit tablet tablets tab tabs capsule cap puff puffs dose doses
po bid tid qid qhs qd prn daily twice once times day days week weeks month months year years
every morning night evening bedtime needed hour hours
doctor patient dr noted plan assessment list history allergies allergy treated being
""".split())

MED_VERBS = {"take", "takes", "taking", "continue", "start", "started", "on", "prescribed"}
COND_CUES = ("treated for", "history of", "assessment", "problem list", "diagnosed with")
ALLERGY_CUES = ("allergies", "allergic", "allergy")
DRUG_SUFFIXES = ("ine", "ol", "pril", "sartan", "statin", "azole", "cillin", "mycin", "pine", "lol",
                 "zepam", "zolam", "gliptin", "flozin", "oxacin", "cycline", "done", "pam", "fen", "ide",
                 "one", "ate", "in", "ax", "an")


@dataclass
class Span:
    start: int
    end: int
    text: str
    score: float


def _tokens(text: str) -> list[re.Match]:
    return list(_TOKEN.finditer(text))


def _context_confidence(text: str, toks: list[re.Match], i: int, j: int) -> float:
    """Heuristic P(span is a medical term) from context only; tokens[i..j] inclusive."""
    conf = 0.45
    span_start, span_end = toks[i].start(), toks[j].end()
    nxt = toks[j + 1].group(0) if j + 1 < len(toks) else ""
    prev = toks[i - 1].group(0).lower() if i > 0 else ""
    line_start = text.rfind("\n", 0, span_start) + 1
    line_prefix = text[line_start:span_start]
    before = text[max(0, span_start - 40):span_start].lower()

    med_cue = bool(_NUM.match(nxt)) or prev in MED_VERBS or bool(re.match(r"^\s*\d+\.\s*$", line_prefix))
    cond_cue = any(c in before for c in COND_CUES)
    allergy_cue = any(c in before for c in ALLERGY_CUES)
    if med_cue:
        conf += 0.30
    if cond_cue:
        conf += 0.25
    if allergy_cue:
        conf += 0.25
    last = toks[j].group(0).lower()
    if last.endswith(DRUG_SUFFIXES) and len(last) >= 6:
        conf += 0.10
    if (j - i + 1) >= 3 and not (med_cue or cond_cue or allergy_cue):
        conf -= 0.15
    return max(0.05, min(0.99, round(conf, 2)))


def find_spans(text: str, floor: float = EXTRACT_FLOOR) -> list[tuple[Span, int, int]]:
    idx = get_index()
    toks = _tokens(text)
    cands: list[tuple[Span, int, int]] = []
    for i in range(len(toks)):
        for j in range(i, min(i + MAX_WINDOW, len(toks))):
            if j > i:
                gap = text[toks[j - 1].end():toks[j].start()]
                if gap.strip(" -") != "" or "\n" in gap:
                    break
            first, last = toks[i].group(0).lower(), toks[j].group(0).lower()
            if first in SKIP or last in SKIP or _NUM.match(first) or _NUM.match(last):
                continue
            window = text[toks[i].start():toks[j].end()]
            if len(window.replace(" ", "")) < 3:
                continue
            hits = idx.search(window, top_k=1)
            if hits and hits[0]["similarity"] >= floor:
                cands.append((Span(toks[i].start(), toks[j].end(), window, hits[0]["similarity"]), i, j))
    # Greedy non-overlapping selection: best similarity first, longer span on ties.
    cands.sort(key=lambda c: (-c[0].score, -(c[0].end - c[0].start), c[0].start))
    chosen: list[tuple[Span, int, int]] = []
    for c in cands:
        if all(c[0].end <= o[0].start or c[0].start >= o[0].end for o in chosen):
            chosen.append(c)
    chosen.sort(key=lambda c: c[0].start)
    return chosen


def extract_with_offsets(text: str) -> list[tuple[ExtractionCandidate, int, int]]:
    """Candidates plus their character offsets (start, end) in `text`."""
    idx = get_index()
    toks = _tokens(text)
    out = []
    for span, i, j in find_spans(text):
        top = idx.search(span.text, top_k=1)
        category = top[0]["category"].lower() if top else "unknown"
        if category not in ("medication", "disease", "treatment"):
            category = "unknown"
        cand = ExtractionCandidate(
            raw_term=span.text,
            normalized_term=re.sub(r"\s+", " ", span.text.lower()).strip(),
            category=category,
            confidence=_context_confidence(text, toks, i, j),
            model=MODEL_ID,
        )
        out.append((cand, span.start, span.end))
    return out


def extract_medical_candidates(transcript: str) -> list[ExtractionCandidate]:
    """Drop-in replacement for backend.correction.extractor.extract_medical_candidates."""
    return [c for c, _, _ in extract_with_offsets(transcript)]
