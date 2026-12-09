"""
Replay the confidence gate over cached signals and score every decision.

Unit of analysis: a *gated decision* = one extracted candidate that was not
identity-protected (it reached the similarity / confidence / margin gate).

Per decision:
  correct_ac  auto-corrected, the span is exactly the labeled span, and the
              written text is one of the item's accepted outputs
  wrong_ac    any other auto-correction: wrong target, a term that needed no
              change, an out-of-dictionary / ambiguous / look-alike item, a
              partial span, or a span that is not a labeled item at all
  review      held for human review (engine action "flagged" or "review_required")
  ignored     below the review threshold; left unchanged without review

Rates (denominator = gated decisions unless stated):
  auto_correct_rate   = AC / gated            ("coverage")
  wrong_ac_rate       = wrong_ac / gated
  wrong_ac_share      = wrong_ac / AC         (selective risk; 1 - precision)
  review_rate         = review / gated
  ignored_rate        = ignored / gated
  recall_correctable  = correctable items fixed correctly / all correctable items

The faithful path (`decide`) calls backend.correction.engine.evaluate_candidate
itself. The vectorised path used for the sweep is checked against it in
backend/gate_eval/test_scoring.py.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from backend.correction.engine import evaluate_candidate, replacement_text, runner_up
from backend.correction.models import CorrectionConfig, ExtractionCandidate
from backend.gate_eval.lexicon import norm
from backend.rag.match import MedicalMatch

GATED_ACTIONS = ("corrected", "review_required", "flagged", "ignored")


@dataclass(frozen=True)
class GateConfig:
    sim: float
    conf: float
    margin: float
    review: float = 0.80
    use_alias_replacement: bool = True
    margin_over_distinct_outputs: bool = True
    # raw-span gate (backend.correction.raw_span); < 0 = off
    raw_sim: float = -1.0
    raw_margin: float = -1.0

    def correction_config(self) -> CorrectionConfig:
        return CorrectionConfig(
            auto_correct_threshold=self.sim, review_threshold=self.review,
            confidence_threshold=self.conf, margin_threshold=self.margin,
            use_alias_replacement=self.use_alias_replacement,
            margin_over_distinct_outputs=self.margin_over_distinct_outputs,
            raw_span_min_sim=self.raw_sim, raw_span_min_margin=self.raw_margin,
        )


LEGACY = GateConfig(0.90, 0.70, 0.05, 0.80, use_alias_replacement=False, margin_over_distinct_outputs=False)


def _matches(rec: dict) -> list[MedicalMatch]:
    return [MedicalMatch(**m) for m in rec["matches"]]


def _candidate(rec: dict) -> ExtractionCandidate:
    return ExtractionCandidate(raw_term=rec["raw_term"], normalized_term=rec["normalized_term"],
                               category=rec["category"], confidence=rec["confidence"], model=rec.get("model"))


def decide(rec: dict, cfg: GateConfig) -> tuple[str, str | None]:
    """(engine action, text written or None). Uses the real engine."""
    if rec["identity"]:
        return "identity_protected", None
    action, _, corr, _ = evaluate_candidate(_candidate(rec), _matches(rec), cfg.correction_config())
    return action, corr.corrected_term if corr else None


def link_item(case: dict, rec: dict) -> dict | None:
    """The labeled item this candidate overlaps most (None = not a labeled span)."""
    best, best_ov = None, 0
    for it in case["items"]:
        a, b = it["start"], it["start"] + len(it["raw_span"])
        for s, e in rec["spans"]:
            ov = min(b, e) - max(a, s)
            if ov > best_ov:
                best, best_ov = it, ov
    return best


def ac_is_correct(rec: dict, item: dict | None, written: str | None) -> bool:
    if item is None or written is None:
        return False
    if norm(rec["raw_term"]) != norm(item["raw_span"]):
        return False
    return norm(written) in {norm(a) for a in item["accept"]}


def outcome(rec: dict, item: dict | None, action: str, written: str | None) -> str:
    if action == "identity_protected":
        return "no_change"
    if action == "corrected":
        return "correct_ac" if ac_is_correct(rec, item, written) else "wrong_ac"
    if action in ("flagged", "review_required"):
        return "review"
    return "ignored"


# ── Vectorised features for the sweep ───────────────────────────────────────

@dataclass
class Features:
    case_index: np.ndarray      # (n,) index into case list
    sim: np.ndarray
    conf: np.ndarray
    margin: np.ndarray
    has_matches: np.ndarray     # bool
    ac_ok: np.ndarray           # bool: an auto-correction here would be correct
    on_correctable: np.ndarray  # bool: correct AC possible on a correctable item (for recall)
    linked_correctable: np.ndarray  # bool: overlaps a correctable item at all
    n_cases: int
    correctable_per_case: np.ndarray
    # raw-span signals of the text that would be written (None = not computed)
    raw_sim: np.ndarray | None = None
    raw_margin: np.ndarray | None = None
    raw_abbrev: np.ndarray | None = None


def features(cases: list[dict], signals: dict, use_alias_replacement=True, margin_over_distinct_outputs=True,
             raw_span: bool = False) -> Features:
    flags = CorrectionConfig(use_alias_replacement=use_alias_replacement,
                             margin_over_distinct_outputs=margin_over_distinct_outputs)
    rows = []
    correctable = np.zeros(len(cases))
    for ci, case in enumerate(cases):
        correctable[ci] = sum(1 for it in case["items"] if it["label_type"] == "correctable")
        for rec in signals[case["case_id"]]:
            if rec["identity"]:
                continue
            ms = _matches(rec)
            item = link_item(case, rec)
            if ms:
                best = ms[0]
                top2 = runner_up(ms, flags)
                sim = best["similarity"]
                margin = sim - (top2["similarity"] if top2 else 0.0)
                written = replacement_text(best, use_alias_replacement)
            else:
                sim, margin, written = 0.0, 0.0, None
            is_corr = bool(item and item["label_type"] == "correctable")
            if raw_span and written is not None:
                from backend.correction.raw_span import raw_span_signal
                rs = raw_span_signal(rec["raw_term"], written)
                raw = (rs.raw_sim, rs.raw_margin, rs.abbreviation)
            else:
                raw = (0.0, 0.0, False)
            rows.append((ci, sim, rec["confidence"], margin, bool(ms), ac_is_correct(rec, item, written),
                         is_corr and ac_is_correct(rec, item, written), is_corr, *raw))
    a = np.array(rows, dtype=object) if rows else np.zeros((0, 11), dtype=object)
    return Features(
        case_index=a[:, 0].astype(int), sim=a[:, 1].astype(float), conf=a[:, 2].astype(float),
        margin=a[:, 3].astype(float), has_matches=a[:, 4].astype(bool), ac_ok=a[:, 5].astype(bool),
        on_correctable=a[:, 6].astype(bool), linked_correctable=a[:, 7].astype(bool),
        n_cases=len(cases), correctable_per_case=correctable,
        raw_sim=a[:, 8].astype(float) if raw_span else None,
        raw_margin=a[:, 9].astype(float) if raw_span else None,
        raw_abbrev=a[:, 10].astype(bool) if raw_span else None,
    )


def actions(f: Features, cfg: GateConfig) -> dict[str, np.ndarray]:
    """Boolean masks per engine branch; mirrors evaluate_candidate exactly."""
    strong = f.has_matches & (f.sim >= cfg.sim) & (f.conf >= cfg.conf)
    passes = f.margin >= cfg.margin
    if cfg.raw_sim >= 0 or cfg.raw_margin >= 0:
        if f.raw_sim is None:
            raise ValueError("raw-span gate requested but features were built without raw_span=True")
        passes = passes & (f.raw_abbrev | ((f.raw_sim >= cfg.raw_sim) & (f.raw_margin >= cfg.raw_margin)))
    corrected = strong & passes
    review_required = strong & ~passes
    flagged = f.has_matches & ~strong & ((f.sim >= cfg.sim) | (f.sim >= cfg.review))
    ignored = ~(corrected | review_required | flagged)
    return dict(corrected=corrected, review_required=review_required, flagged=flagged, ignored=ignored)


COUNT_KEYS = ("gated", "ac", "correct", "wrong", "review", "ignored", "fixed_correctable",
              "reviewed_correctable", "correctable")


def per_case_counts(f: Features, cfg: GateConfig) -> dict[str, np.ndarray]:
    m = actions(f, cfg)
    bc = lambda mask: np.bincount(f.case_index[mask], minlength=f.n_cases).astype(float)  # noqa: E731
    ones = np.ones_like(f.sim, dtype=bool)
    return dict(
        gated=bc(ones), ac=bc(m["corrected"]), correct=bc(m["corrected"] & f.ac_ok),
        wrong=bc(m["corrected"] & ~f.ac_ok), review=bc(m["review_required"] | m["flagged"]),
        ignored=bc(m["ignored"]), fixed_correctable=bc(m["corrected"] & f.on_correctable),
        reviewed_correctable=bc((m["review_required"] | m["flagged"]) & f.linked_correctable),
        correctable=f.correctable_per_case.astype(float),
    )


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def rates(c: dict) -> dict:
    """Works on scalars (totals) or arrays (bootstrap replicates)."""
    return dict(
        auto_correct_rate=_div(c["ac"], c["gated"]),
        wrong_ac_rate=_div(c["wrong"], c["gated"]),
        wrong_ac_share=_div(c["wrong"], c["ac"]),
        precision=_div(c["correct"], c["ac"]),
        review_rate=_div(c["review"], c["gated"]),
        ignored_rate=_div(c["ignored"], c["gated"]),
        recall_correctable=_div(c["fixed_correctable"], c["correctable"]),
        # garbled terms with a dictionary target that end up neither fixed nor
        # sent to review: the error silently stays in the transcript
        correctable_left_silent=1 - _div(np.asarray(c["fixed_correctable"]) + np.asarray(c["reviewed_correctable"]),
                                         c["correctable"]),
    )


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided binomial interval (treats decisions as independent)."""
    from math import exp, lgamma, log

    if n == 0:
        return 0.0, 1.0

    def cdf(x: int, p: float) -> float:
        # log-space binomial pmf: exact enough and safe for large n
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 1.0 if x >= n else 0.0
        lc = lgamma(n + 1)
        return min(1.0, sum(exp(lc - lgamma(i + 1) - lgamma(n - i + 1) + i * log(p) + (n - i) * log(1 - p))
                            for i in range(x + 1)))

    def solve(f, lo=0.0, hi=1.0):
        for _ in range(100):
            mid = (lo + hi) / 2
            if f(mid):
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(lambda p: 1 - cdf(k - 1, p) < alpha / 2)
    upper = 1.0 if k == n else solve(lambda p: cdf(k, p) > alpha / 2)
    return lower, upper


def bootstrap_weights(n_cases: int, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """(n_boot, n_cases) multiplicities for a case-level (cluster) bootstrap."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cases, size=(n_boot, n_cases))
    w = np.zeros((n_boot, n_cases))
    np.add.at(w, (np.arange(n_boot)[:, None], idx), 1.0)
    return w


def summarize(f: Features, cfg: GateConfig, w: np.ndarray) -> dict:
    """Point estimates + 95% percentile bootstrap intervals for one config."""
    pc = per_case_counts(f, cfg)
    totals = {k: float(v.sum()) for k, v in pc.items()}
    point = {k: float(v) for k, v in rates(totals).items()}
    boot = rates({k: w @ v for k, v in pc.items()})
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}
    # The percentile bootstrap collapses to [0, 0] when no wrong auto-correction
    # is observed; the exact binomial interval does not.
    cp = clopper_pearson(int(totals["wrong"]), int(totals["ac"]))
    return dict(config=asdict(cfg), counts=totals, rates=point, ci95=ci,
                wrong_ac_share_clopper_pearson95=[cp[0], cp[1]])


# ── Item-level breakdown (faithful engine path) ─────────────────────────────

_PRIORITY = {"wrong_ac": 0, "correct_ac": 1, "review": 2, "ignored": 3, "no_change": 4}


def item_outcomes(cases: list[dict], signals: dict, cfg: GateConfig):
    """
    Returns (items, spurious): one (case_id, item, outcome, written) per labeled
    item, where outcome is the worst outcome among candidates linked to it
    (wrong_ac > correct_ac > review > ignored > no_change) or "not_extracted";
    and (case_id, rec, outcome, written) for candidates that match no item.
    """
    items, spurious = [], []
    for case in cases:
        linked: dict[str, tuple[str, str | None]] = {}
        for rec in signals[case["case_id"]]:
            action, written = decide(rec, cfg)
            item = link_item(case, rec)
            o = outcome(rec, item, action, written)
            if item is None:
                spurious.append((case["case_id"], rec, o, written))
                continue
            prev = linked.get(item["item_id"])
            if prev is None or _PRIORITY[o] < _PRIORITY[prev[0]]:
                linked[item["item_id"]] = (o, written)
        for it in case["items"]:
            o, written = linked.get(it["item_id"], ("not_extracted", None))
            items.append((case["case_id"], it, o, written))
    return items, spurious
