"""Grid evaluation and the pre-registered threshold-selection rule (shared by sweep, ablations, final run)."""

from __future__ import annotations

import numpy as np

from backend.gate_eval.scoring import COUNT_KEYS, Features, GateConfig, per_case_counts, rates

MAX_UB = 0.03
RULE = (f"maximise DEV auto_correct_rate subject to upper 95% bootstrap bound of wrong_ac_share <= {MAX_UB:.0%}; "
        "ties -> stricter thresholds; if none qualifies -> lowest upper bound")
OFF = -1.0  # a margin / confidence threshold of -1 can never reject (gate disabled)


def evaluate_grid(f: Features, configs: list[GateConfig], w: np.ndarray, chunk: int = 500):
    """Returns rows [(cfg, totals, rates)] and the bootstrap 97.5th percentile of wrong_ac_share per config."""
    w32 = w.astype(np.float32)
    rows, ubs = [], np.zeros(len(configs))
    for start in range(0, len(configs), chunk):
        part = configs[start:start + chunk]
        pcs = [per_case_counts(f, g) for g in part]
        wrong = np.stack([p["wrong"] for p in pcs]).astype(np.float32) @ w32.T
        ac = np.stack([p["ac"] for p in pcs]).astype(np.float32) @ w32.T
        share = np.divide(wrong, ac, out=np.zeros_like(wrong), where=ac > 0)
        ubs[start:start + len(part)] = np.percentile(share, 97.5, axis=1)
        for g, p in zip(part, pcs):
            tot = {k: float(p[k].sum()) for k in COUNT_KEYS}
            rows.append((g, tot, {k: float(v) for k, v in rates(tot).items()}))
    return rows, ubs


def select(rows, ubs, max_ub: float = MAX_UB) -> tuple[int, bool]:
    ok = [i for i in range(len(rows)) if ubs[i] <= max_ub]
    if not ok:
        return int(np.argmin(ubs)), False
    g = lambda i: rows[i][0]  # noqa: E731
    key = lambda i: (rows[i][2]["auto_correct_rate"], g(i).sim, g(i).conf, g(i).margin,  # noqa: E731
                     getattr(g(i), "raw_sim", OFF), getattr(g(i), "raw_margin", OFF))
    return max(ok, key=key), True
