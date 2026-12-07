"""What each gate adds: no gate / similarity only / similarity + confidence / all three."""

from __future__ import annotations

import numpy as np

from backend.gate_eval.scoring import Features, GateConfig, summarize
from backend.gate_eval.selection import OFF, evaluate_grid, select


def at_operating_point(chosen: GateConfig) -> list[tuple[str, GateConfig]]:
    """Drop gates one at a time from the chosen thresholds."""
    s, c, m = chosen.sim, chosen.conf, chosen.margin
    return [
        ("no gate (auto-correct every retrieved match)", GateConfig(0.0, OFF, OFF)),
        ("similarity only", GateConfig(s, OFF, OFF)),
        ("similarity + confidence", GateConfig(s, c, OFF)),
        ("similarity + confidence + margin (chosen)", GateConfig(s, c, m)),
    ]


def retune(f: Features, w: np.ndarray, sim_grid, conf_grid) -> dict[str, tuple[GateConfig, bool]]:
    """Best thresholds for each gate subset under the same pre-registered rule (DEV only)."""
    out = {}
    for name, cfgs in (
        ("similarity only", [GateConfig(float(s), OFF, OFF) for s in sim_grid]),
        ("similarity + confidence", [GateConfig(float(s), float(c), OFF) for s in sim_grid for c in conf_grid]),
    ):
        rows, ubs = evaluate_grid(f, cfgs, w)
        i, ok = select(rows, ubs)
        out[name] = (rows[i][0], ok)
    return out


def table(rows: list[tuple[str, dict]]) -> str:
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    out = ["| variant | sim / conf / margin | auto-corrected | wrong auto-corrections | wrong-AC rate | "
           "wrong-AC share (exact binomial 95%) | review rate | recall (correctable) |",
           "|---|---|---|---|---|---|---|---|"]
    for name, s in rows:
        g, k, r, ci = s["config"], s["counts"], s["rates"], s["ci95"]
        cp = s["wrong_ac_share_clopper_pearson95"]
        fmt = lambda v: "off" if v == OFF else f"{v:.2f}"  # noqa: E731
        out.append(
            f"| {name} | {fmt(g['sim'])} / {fmt(g['conf'])} / {fmt(g['margin'])} | {k['ac']:.0f} | {k['wrong']:.0f} | "
            f"{pct(r['wrong_ac_rate'])} [{pct(ci['wrong_ac_rate'][0])}, {pct(ci['wrong_ac_rate'][1])}] | "
            f"{pct(r['wrong_ac_share'])} [{pct(cp[0])}, {pct(cp[1])}] | "
            f"{pct(r['review_rate'])} [{pct(ci['review_rate'][0])}, {pct(ci['review_rate'][1])}] | "
            f"{pct(r['recall_correctable'])} |")
    return "\n".join(out) + "\n"


def summarize_all(f: Features, f_legacy: Features, w, chosen: GateConfig, retuned: dict) -> dict:
    point = [(n, summarize(f, g, w)) for n, g in at_operating_point(chosen)]
    legacy_logic = GateConfig(chosen.sim, chosen.conf, chosen.margin,
                              use_alias_replacement=False, margin_over_distinct_outputs=False)
    point.append(("chosen thresholds, legacy logic (combination insert, raw margin)", summarize(f_legacy, legacy_logic, w)))
    tuned = [(f"{n} (re-tuned on DEV)", summarize(f, g, w)) for n, (g, _) in retuned.items()]
    tuned.append(("similarity + confidence + margin (chosen)", summarize(f, chosen, w)))
    return dict(at_operating_point=point, retuned=tuned)
