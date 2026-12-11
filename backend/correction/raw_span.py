"""
Raw-span check: does the text actually in the transcript support the edit?

The similarity gate scores the extractor's *guess* (normalized_term) against
the dictionary, never the transcript (docs/AUDIT.md, G2). If the LLM is
confidently wrong and names a real drug, similarity, margin and confidence
all pass. This module compares the raw span itself with the text a
correction would write, using only characters, so the LLM cannot vouch for
its own guess.

Two measures, both computed from strings alone (no model, no network):

  raw_sim     Character similarity between the raw span and the written text
              (normalised Levenshtein over [a-z0-9], spaces and punctuation
              dropped, so word splits like "metfor min" are not penalised).
              The written text is also compared without a salt suffix
              ("Tramadol Hcl" -> "Tramadol"); the higher score is kept.

  raw_margin  raw_sim minus the best character similarity between the raw
              span and any dictionary surface that would write *different*
              text. A blend such as "glypizide" is close to Glipizide and to
              Glyburide; the margin is small, so the edit is not trusted.

Abbreviations ("HTN" -> "Hypertension") share almost no characters with
their expansion. They pass the raw-span check instead if the raw span is a
Schwartz & Hearst (2003) short form of the written text: every character of
the short form appears in order in the long form, the first one at the start
of a word. The written text must also be at least twice as long as the
short form (an expansion, not a near-identical string such as PO -> POF).

The thresholds for raw_sim and raw_margin are chosen on DEV only; see
docs/RAW_SPAN_GATE_PLAN.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import extract

from backend.rag.aliasing import strip_salt_form

_NON_ALNUM = re.compile(r"[^a-z0-9]")


def chars(text: str) -> str:
    return _NON_ALNUM.sub("", text.lower())


def edit_sim(a: str, b: str) -> float:
    """1 - Levenshtein(a, b) / max(len) over [a-z0-9]; 0.0 if either side is empty."""
    a, b = chars(a), chars(b)
    if not a or not b:
        return 0.0
    return float(Levenshtein.normalized_similarity(a, b))


def output_forms(written: str) -> list[str]:
    forms = [written]
    base = strip_salt_form(written)
    if base:
        forms.append(base)
    return forms


def raw_sim(raw: str, written: str) -> float:
    return max(edit_sim(raw, f) for f in output_forms(written))


_SHORT_FORM = re.compile(r"[A-Za-z0-9]{2,6}")


def is_short_form(raw: str) -> bool:
    """A single token of 2-6 letters/digits with at least two capitals (HTN, AFib, T2DM)."""
    return bool(_SHORT_FORM.fullmatch(raw.strip())) and sum(ch.isupper() for ch in raw) >= 2


def schwartz_hearst(short: str, long: str) -> bool:
    """
    Schwartz & Hearst (2003) short-form/long-form match: scan both strings
    right to left; every short-form character must be found in order in the
    long form, and the first short-form character must start a word.
    """
    s, lf = chars(short), long.lower()
    if not s:
        return False
    si, li = len(s) - 1, len(lf) - 1
    while si >= 0:
        c = s[si]
        while li >= 0 and (lf[li] != c or (si == 0 and li > 0 and lf[li - 1].isalnum())):
            li -= 1
        if li < 0:
            return False
        si -= 1
        li -= 1
    return True


def abbreviation_supported(raw: str, written: str) -> bool:
    return (is_short_form(raw) and len(chars(written)) >= 2 * len(chars(raw))
            and any(schwartz_hearst(raw, f) for f in output_forms(written)))


@dataclass(frozen=True)
class RawSpanSignal:
    raw_sim: float
    rival_sim: float          # best raw-span similarity to a surface that writes different text
    rival_text: str | None
    abbreviation: bool        # passes the Schwartz-Hearst abbreviation path

    @property
    def raw_margin(self) -> float:
        return self.raw_sim - self.rival_sim


class RivalIndex:
    """Every dictionary surface form, for the nearest-different-output search."""

    def __init__(self, surfaces: Iterable[tuple[str, str]]):
        # (surface text, canonical term it belongs to)
        pairs = sorted({(t, c) for t, c in surfaces if chars(t)})
        self.texts = [chars(t) for t, _ in pairs]
        self.canon = [c for _, c in pairs]
        self.surface = [t for t, _ in pairs]

    def best_rival(self, raw: str, written: str) -> tuple[float, str | None]:
        q = chars(raw)
        if not q:
            return 0.0, None
        exclude = {chars(f) for f in output_forms(written)}
        # Top hits by normalised Levenshtein; the first one whose surface and
        # canonical term both differ from the written text is the rival.
        for _, score, i in extract(q, self.texts, scorer=Levenshtein.normalized_similarity, limit=50):
            if self.texts[i] in exclude or chars(self.canon[i]) in exclude:
                continue
            return float(score), self.surface[i]
        return 0.0, None


@lru_cache(maxsize=1)
def default_rival_index() -> RivalIndex:
    """Surfaces of the committed dictionary (canonical names, generated and manual aliases)."""
    from backend.gate_eval.lexicon import get_lexicon
    lex = get_lexicon()
    return RivalIndex((s.text, s.canonical) for s in lex.surfaces)


def raw_span_signal(raw: str, written: str, index: RivalIndex | None = None) -> RawSpanSignal:
    index = index or default_rival_index()
    rival, rival_text = index.best_rival(raw, written)
    return RawSpanSignal(raw_sim=raw_sim(raw, written), rival_sim=rival, rival_text=rival_text,
                         abbreviation=abbreviation_supported(raw, written))


def raw_span_passes(sig: RawSpanSignal, min_sim: float, min_margin: float) -> bool:
    """Auto-correction is allowed only if the raw span supports it. A threshold < 0 disables that part."""
    if min_sim < 0 and min_margin < 0:
        return True
    if sig.abbreviation:
        return True
    return sig.raw_sim >= min_sim and sig.raw_margin >= min_margin
