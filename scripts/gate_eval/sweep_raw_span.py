"""
DEV-only selection for the raw-span gate and the baselines (docs/RAW_SPAN_GATE_PLAN.md).

    python scripts/gate_eval/sweep_raw_span.py --backend production

Same rule as the original sweep (backend.gate_eval.selection.RULE), same
bootstrap (2000 case resamples, seed 0). Selected configurations are written
to results/dev_selection_<backend>_rawspan.json; final_test_run.py reads them
and evaluates them on TEST in the same single run as everything else.

Variants selected here:
  raw_span_full   similarity x confidence x margin x raw_sim x raw_margin, jointly
  raw_span_only   raw_sim x raw_margin; similarity / confidence / margin off
  confidence_only confidence threshold only (similarity 0, margin off)
  edit_distance   edit-distance corrector: similarity x margin
  llm_direct      nothing to tune; reported for completeness
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.gate_eval.baselines import (  # noqa: E402
    edit_distance_features, llm_direct_features, llm_direct_on_identity_protected,
)
from backend.gate_eval.scoring import GateConfig, bootstrap_weights, features, summarize  # noqa: E402
from backend.gate_eval.selection import OFF, RULE, evaluate_grid, select  # noqa: E402

DIR = ROOT / "eval_data" / "gate_eval"
RES = DIR / "results"
N_BOOT, BOOT_SEED = 2000, 0

# Pre-registered grids (docs/RAW_SPAN_GATE_PLAN.md). The first three are the original sweep's.
SIM_GRID = np.round(np.arange(0.40, 1.0001, 0.01), 2)
CONF_GRID = np.round(np.arange(0.0, 0.96, 0.05), 2)
MARGIN_GRID = np.array([0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30])
RAW_SIM_GRID = [OFF] + [round(x, 2) for x in np.arange(0.50, 0.9001, 0.05)]
RAW_MARGIN_GRID = [OFF] + [round(x, 2) for x in np.arange(0.0, 0.3001, 0.05)]
CONF_ONLY_GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)
ED_SIM_GRID = np.round(np.arange(0.50, 1.0001, 0.01), 2)
ED_MARGIN_GRID = np.round(np.arange(0.0, 0.3001, 0.05), 2)
LLM_DIRECT = GateConfig(0.0, OFF, OFF, review=2.0)  # see baselines.llm_direct_features


def load(split: str, backend: str):
    raw = (DIR / f"{split}.json").read_bytes()
    sig = json.loads((DIR / "signals" / f"{split}_{backend}.json").read_text(encoding="utf-8"))
    if sig["split_sha256"] != hashlib.sha256(raw).hexdigest():
        sys.exit(f"signals were collected on a different {split}.json")
    return json.loads(raw)["cases"], sig["cases"]


def nonzero(rows, ubs):
    """Amendment 1 (docs/RAW_SPAN_GATE_PLAN.md): a configuration that makes no DEV
    auto-correction has wrong-AC share 0 and would trivially satisfy the rule."""
    keep = [i for i, r in enumerate(rows) if r[1]["ac"] > 0]
    return [rows[i] for i in keep], ubs[keep]


def best(f, configs, w):
    """Apply the pre-registered rule; returns (config, rule satisfied, bootstrap upper bound, grid size)."""
    rows, ubs = nonzero(*evaluate_grid(f, configs, w))
    i, ok = select(rows, ubs)
    return rows[i][0], ok, float(ubs[i]), len(rows), int((ubs <= 0.03).sum())


def select_all(cases, signals) -> dict:
    f = features(cases, signals, raw_span=True)
    w = bootstrap_weights(f.n_cases, N_BOOT, BOOT_SEED)
    out = {}

    # raw_span_full: evaluate per raw-span pair and keep the rule's choice across all of them.
    # select() is applied to the union, so chunking does not change the result.
    pairs = [(rs, rm) for rs in RAW_SIM_GRID for rm in RAW_MARGIN_GRID if not (rs == OFF and rm == OFF)]
    winners, n_total, n_ok = [], 0, 0
    for rs, rm in pairs:
        cfgs = [GateConfig(float(s), float(c), float(m), raw_sim=rs, raw_margin=rm)
                for s in SIM_GRID for c in CONF_GRID for m in MARGIN_GRID]
        rows, ubs = nonzero(*evaluate_grid(f, cfgs, w))
        n_total += len(rows)
        n_ok += int((ubs <= 0.03).sum())
        i, _ = select(rows, ubs)
        winners.append((rows[i], ubs[i]))
    i, ok = select([r for r, _ in winners], np.array([u for _, u in winners]))
    out["raw_span_full"] = (winners[i][0][0], ok, float(winners[i][1]), n_total, n_ok)

    out["raw_span_only"] = best(f, [GateConfig(0.0, OFF, OFF, raw_sim=rs, raw_margin=rm)
                                    for rs, rm in pairs], w)
    out["confidence_only"] = best(f, [GateConfig(0.0, float(c), OFF) for c in CONF_ONLY_GRID], w)
    fe = edit_distance_features(cases, signals)
    out["edit_distance"] = best(fe, [GateConfig(float(s), OFF, float(m), review=2.0)
                                     for s in ED_SIM_GRID for m in ED_MARGIN_GRID], w)
    return dict(f=f, fe=fe, fl=llm_direct_features(cases, signals), w=w, chosen=out)


def describe(sel: dict, cases, signals) -> dict:
    f, fe, fl, w = sel["f"], sel["fe"], sel["fl"], sel["w"]
    feats = dict(raw_span_full=f, raw_span_only=f, confidence_only=f, edit_distance=fe)
    res = {}
    for name, (cfg, ok, ub, n, n_ok) in sel["chosen"].items():
        s = summarize(feats[name], cfg, w)
        res[name] = dict(config=s["config"], rule_satisfied=ok, upper95_wrong_ac_share=ub,
                         n_configs=n, configs_satisfying_rule=n_ok, dev=s)
    res["llm_direct"] = dict(config=None, rule_satisfied=None, dev=summarize(fl, LLM_DIRECT, w),
                             identity_protected=llm_direct_on_identity_protected(cases, signals))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="production", choices=["local", "production"])
    args = ap.parse_args()
    cases, signals = load("dev", args.backend)
    sel = select_all(cases, signals)
    res = describe(sel, cases, signals)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    doc = dict(backend=args.backend, rule=RULE, plan="docs/RAW_SPAN_GATE_PLAN.md", git_head=head,
               grids=dict(sim=SIM_GRID.tolist(), conf=CONF_GRID.tolist(), margin=MARGIN_GRID.tolist(),
                          raw_sim=RAW_SIM_GRID, raw_margin=RAW_MARGIN_GRID, confidence_only=CONF_ONLY_GRID.tolist(),
                          edit_distance_sim=ED_SIM_GRID.tolist(), edit_distance_margin=ED_MARGIN_GRID.tolist()),
               bootstrap=dict(n=N_BOOT, seed=BOOT_SEED, unit="case"), variants=res)
    path = RES / f"dev_selection_{args.backend}_rawspan.json"
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    fmt = lambda v: "off" if v is None or v == OFF else f"{v:.2f}"  # noqa: E731
    lines = [f"# DEV selection: raw-span gate and baselines ({args.backend} backend)\n",
             "Generated by `scripts/gate_eval/sweep_raw_span.py`. Rule: " + RULE + ". "
             "Selected on DEV only; these are in-sample figures.\n",
             "| variant | sim / conf / margin / raw_sim / raw_margin | rule satisfied | auto-corrected | wrong | "
             "wrong-AC share (exact 95%) | review rate | recall (correctable) | correctable left silent |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, v in res.items():
        s = v["dev"]
        g, k, r, cp = s["config"], s["counts"], s["rates"], s["wrong_ac_share_clopper_pearson95"]
        thr = " / ".join(fmt(g[x]) for x in ("sim", "conf", "margin", "raw_sim", "raw_margin")) if v["config"] else "n/a"
        lines.append(f"| {name} | {thr} | {v['rule_satisfied']} | {k['ac']:.0f} | {k['wrong']:.0f} | "
                     f"{pct(r['wrong_ac_share'])} [{pct(cp[0])}, {pct(cp[1])}] | {pct(r['review_rate'])} | "
                     f"{pct(r['recall_correctable'])} | {pct(r['correctable_left_silent'])} |")
    ip = res["llm_direct"]["identity_protected"]
    lines.append(f"\nllm_direct on identity-protected candidates (not in the rates above): {ip}\n")
    (RES / f"dev_selection_{args.backend}_rawspan.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
