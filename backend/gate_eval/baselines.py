"""
Baselines for the confidence gate, scored on exactly the same gated decisions
and with the same definition of a correct auto-correction (scoring.py).

  edit_distance   A plain spelling corrector over the same dictionary: the raw
                  span is replaced by the nearest dictionary surface by
                  normalised Levenshtein similarity, if that similarity and its
                  margin over the nearest surface writing different text clear
                  two thresholds (tuned on DEV). No LLM, no embeddings.
                  Below the similarity threshold it leaves the span alone;
                  above it but with too small a margin (ambiguous) it sends
                  the span to review, as the engine does.
  llm_direct      The LLM corrects the term itself: write the extractor's
                  normalized_term whenever it differs from the raw span. No
                  retrieval, no gate, nothing to tune. Caveat: the extraction
                  prompt asks for a canonical search key, not a final edit.
  confidence_only The production engine with similarity and margin disabled:
                  the top retrieved match is written when the LLM's
                  self-reported confidence clears one threshold (tuned on DEV).
                  Uses GateConfig(sim=0, conf=t, margin=off) and the vectorised
                  scorer, so it needs nothing here.

Each tunable baseline is tuned with the same pre-registered rule as the gate
(selection.RULE). See docs/RAW_SPAN_GATE_PLAN.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import extract

from backend.correction.raw_span import chars
from backend.gate_eval.lexicon import get_lexicon, norm
from backend.gate_eval.scoring import Features, ac_is_correct, link_item

OFF = -1.0


@dataclass(frozen=True)
class EditDistanceConfig:
    sim: float
    margin: float


class EditDistanceCorrector:
    """Nearest dictionary surface by characters. Writes the canonical term, or
    the ingredient itself for a combination-ingredient alias (the same output
    rule as the engine's use_alias_replacement)."""

    def __init__(self):
        lex = get_lexicon()
        out: dict[str, str] = {}
        for s in lex.surfaces:
            key = chars(s.text)
            if not key:
                continue
            written = s.text if s.kind == "ingredient" else s.canonical
            out.setdefault(key, written)  # first surface wins: canonical names are listed first
        self.keys = list(out)
        self.written = [out[k] for k in self.keys]

    def propose(self, raw: str) -> tuple[str | None, float, float]:
        """(text to write, similarity, margin over the best surface writing different text)."""
        q = chars(raw)
        if not q:
            return None, 0.0, 0.0
        hits = extract(q, self.keys, scorer=Levenshtein.normalized_similarity, limit=50)
        if not hits:
            return None, 0.0, 0.0
        _, best, i = hits[0]
        w = self.written[i]
        rival = next((s for _, s, j in hits[1:] if norm(self.written[j]) != norm(w)), 0.0)
        return w, float(best), float(best - rival)


@lru_cache(maxsize=1)
def edit_distance_corrector() -> EditDistanceCorrector:
    return EditDistanceCorrector()


def _gated(cases, signals):
    for ci, case in enumerate(cases):
        for rec in signals[case["case_id"]]:
            if rec["identity"]:
                continue
            yield ci, case, rec


def edit_distance_features(cases: list[dict], signals: dict) -> Features:
    """Features whose `sim`/`margin` are the edit-distance corrector's, so the
    vectorised scorer and bootstrap can be reused (conf is unused: set to 1)."""
    ed = edit_distance_corrector()
    rows = []
    correctable = np.array([sum(it["label_type"] == "correctable" for it in c["items"]) for c in cases], float)
    for ci, case, rec in _gated(cases, signals):
        w, s, m = ed.propose(rec["raw_term"])
        item = link_item(case, rec)
        ok = ac_is_correct(rec, item, w)
        is_corr = bool(item and item["label_type"] == "correctable")
        rows.append((ci, s, 1.0, m, w is not None, ok, is_corr and ok, is_corr))
    return _to_features(rows, len(cases), correctable)


def llm_direct_features(cases: list[dict], signals: dict) -> Features:
    """Features where `has_matches` marks a decision the LLM would edit
    (normalized_term differs from the raw span) and sim = 1 there, so the
    config GateConfig(0, OFF, OFF, review=2) auto-corrects exactly those and
    ignores the rest."""
    rows = []
    correctable = np.array([sum(it["label_type"] == "correctable" for it in c["items"]) for c in cases], float)
    for ci, case, rec in _gated(cases, signals):
        w = rec["normalized_term"]
        edits = bool(w.strip()) and norm(w) != norm(rec["raw_term"])
        item = link_item(case, rec)
        ok = edits and ac_is_correct(rec, item, w)
        is_corr = bool(item and item["label_type"] == "correctable")
        rows.append((ci, 1.0 if edits else 0.0, 1.0, 1.0, edits, ok, is_corr and ok, is_corr))
    return _to_features(rows, len(cases), correctable)


def llm_direct_on_identity_protected(cases: list[dict], signals: dict) -> dict:
    """Candidates the engine leaves alone because the raw span is already a
    dictionary term, but that the LLM would still rewrite (e.g. a correct brand
    name turned into its generic). Reported, not part of the gated rates."""
    n = changed = ok = 0
    for case in cases:
        for rec in signals[case["case_id"]]:
            if not rec["identity"]:
                continue
            n += 1
            w = rec["normalized_term"]
            if w.strip() and norm(w) != norm(rec["raw_term"]):
                changed += 1
                ok += ac_is_correct(rec, link_item(case, rec), w)
    return dict(identity_protected=n, llm_would_change=changed, of_which_acceptable=ok)


def _to_features(rows, n_cases, correctable) -> Features:
    a = np.array(rows, dtype=object) if rows else np.zeros((0, 8), dtype=object)
    return Features(
        case_index=a[:, 0].astype(int), sim=a[:, 1].astype(float), conf=a[:, 2].astype(float),
        margin=a[:, 3].astype(float), has_matches=a[:, 4].astype(bool), ac_ok=a[:, 5].astype(bool),
        on_correctable=a[:, 6].astype(bool), linked_correctable=a[:, 7].astype(bool),
        n_cases=n_cases, correctable_per_case=correctable,
    )
