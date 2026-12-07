"""
DEV-only threshold sweep, risk-coverage curve and threshold selection.

    python scripts/gate_eval/sweep.py --backend local

Selection rule (pre-registered in docs/AUDIT.md before any DEV data existed):
  choose the (similarity, confidence, margin) triple that maximises DEV
  auto-correct rate subject to: the upper end of the 95% case-level bootstrap
  interval of wrong_ac_share (wrong / auto-corrected) is <= 3%. Ties go to
  stricter thresholds (higher similarity, then confidence, then margin). If no
  triple qualifies, take the one with the lowest upper bound.

Outputs (eval_data/gate_eval/results/):
  dev_sweep_<backend>.csv          every grid point
  dev_selection_<backend>.json     chosen thresholds + DEV metrics with 95% CIs
  dev_operating_points_<backend>.md  precision/recall table
  risk_coverage_dev_<backend>.png  risk-coverage curve
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.gate_eval.scoring import (  # noqa: E402
    COUNT_KEYS, LEGACY, GateConfig, bootstrap_weights, features, per_case_counts, rates, summarize,
)

DIR = ROOT / "eval_data" / "gate_eval"
RES = DIR / "results"
MAX_UB = 0.03
N_BOOT = 2000
BOOT_SEED = 0
SIM_GRID = np.round(np.arange(0.40, 1.0001, 0.01), 2)
CONF_GRID = np.round(np.arange(0.0, 0.96, 0.05), 2)
MARGIN_GRID = np.array([0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30])
RULE = (f"maximise DEV auto_correct_rate subject to upper 95% bootstrap bound of wrong_ac_share <= {MAX_UB:.0%}; "
        "ties -> stricter thresholds; if none qualifies -> lowest upper bound")


def load_dev(backend: str):
    raw = (DIR / "dev.json").read_bytes()
    dev = json.loads(raw)
    sig = json.loads((DIR / "signals" / f"dev_{backend}.json").read_text(encoding="utf-8"))
    if sig["split_sha256"] != hashlib.sha256(raw).hexdigest():
        sys.exit("signals were collected on a different dev.json; re-run collect_signals.py")
    return dev["cases"], sig["cases"]


def grid() -> list[GateConfig]:
    return [GateConfig(float(s), float(c), float(m)) for s in SIM_GRID for c in CONF_GRID for m in MARGIN_GRID]


def sweep(cases, signals):
    f = features(cases, signals)
    configs = grid()
    w = bootstrap_weights(f.n_cases, N_BOOT, BOOT_SEED).astype(np.float32)
    rows, ubs = [], np.zeros(len(configs))
    chunk = 500
    for start in range(0, len(configs), chunk):
        part = configs[start:start + chunk]
        pcs = [per_case_counts(f, g) for g in part]
        wrong = np.stack([p["wrong"] for p in pcs]).astype(np.float32) @ w.T
        ac = np.stack([p["ac"] for p in pcs]).astype(np.float32) @ w.T
        share = np.divide(wrong, ac, out=np.zeros_like(wrong), where=ac > 0)
        ubs[start:start + len(part)] = np.percentile(share, 97.5, axis=1)
        for g, p in zip(part, pcs):
            tot = {k: float(p[k].sum()) for k in COUNT_KEYS}
            rows.append((g, tot, {k: float(v) for k, v in rates(tot).items()}))
    return f, w.astype(float), rows, ubs


def select(rows, ubs):
    ok = [i for i in range(len(rows)) if ubs[i] <= MAX_UB]
    if not ok:
        i = int(np.argmin(ubs))
        return i, False
    key = lambda i: (rows[i][2]["auto_correct_rate"], rows[i][0].sim, rows[i][0].conf, rows[i][0].margin)  # noqa: E731
    return max(ok, key=key), True


def frontier(rows):
    """Pareto frontier: lowest wrong_ac_share achievable at each auto-correct rate or higher."""
    pts = sorted(((r[2]["auto_correct_rate"], r[2]["wrong_ac_share"]) for r in rows if r[1]["ac"] > 0), reverse=True)
    out, best = [], float("inf")
    for cov, risk in pts:
        if risk < best:
            best = risk
            out.append((cov, risk))
    return sorted(out)


def plot(rows, chosen, legacy_rates, path: Path, backend: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cov = np.array([r[2]["auto_correct_rate"] for r in rows])
    risk = np.array([r[2]["wrong_ac_share"] for r in rows])
    fr = np.array(frontier(rows))
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
    ax.scatter(cov, risk, s=3, color="#c8ccd4", label="grid points", rasterized=True)
    ax.plot(fr[:, 0], fr[:, 1], color="#2a6fdb", lw=1.8, label="frontier (min risk at ≥ coverage)")
    ax.axhline(MAX_UB, color="#888", ls=":", lw=1)
    ax.scatter([legacy_rates["auto_correct_rate"]], [legacy_rates["wrong_ac_share"]], color="#d1495b", s=40, zorder=5,
               label="legacy (0.90 / 0.70 / 0.05, legacy logic)")
    c = chosen["rates"]
    ax.scatter([c["auto_correct_rate"]], [c["wrong_ac_share"]], color="#1b998b", s=50, marker="D", zorder=6,
               label="chosen (rule: bootstrap upper 95% ≤ 3%)")
    ax.set_xlabel("auto-correct rate (share of gated candidates)")
    ax.set_ylabel("wrong auto-corrections / auto-corrections")
    ax.set_title(f"Risk-coverage on DEV ({backend} backend)")
    ax.set_xlim(0, max(0.05, cov.max() * 1.05))
    ax.set_ylim(0, min(1.0, max(0.1, risk.max() * 1.05)))
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pct(x):
    return f"{100 * x:.1f}%"


def table(points: list[tuple[str, dict]]) -> str:
    head = ("| operating point | sim / conf / margin | gated | auto-corrected | wrong auto-corrections | "
            "auto-correct rate | wrong-AC rate | wrong-AC share (bootstrap) | wrong-AC share (exact binomial) | "
            "review rate | ignored rate | precision | recall (correctable) | correctable left silent |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for name, s in points:
        r, ci, k, g = s["rates"], s["ci95"], s["counts"], s["config"]
        cp = s["wrong_ac_share_clopper_pearson95"]
        f = lambda key: f"{pct(r[key])} [{pct(ci[key][0])}, {pct(ci[key][1])}]"  # noqa: E731
        lines.append(f"| {name} | {g['sim']:.2f} / {g['conf']:.2f} / {g['margin']:.3f} | {k['gated']:.0f} | {k['ac']:.0f} | "
                     f"{k['wrong']:.0f} | {f('auto_correct_rate')} | {f('wrong_ac_rate')} | {f('wrong_ac_share')} | "
                     f"[{pct(cp[0])}, {pct(cp[1])}] | "
                     f"{f('review_rate')} | {f('ignored_rate')} | {f('precision')} | {f('recall_correctable')} | "
                     f"{f('correctable_left_silent')} |")
    return head + "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="local", choices=["local", "production"])
    args = ap.parse_args()
    cases, signals = load_dev(args.backend)
    f, w, rows, ubs = sweep(cases, signals)
    idx, qualified = select(rows, ubs)
    chosen_cfg = rows[idx][0]
    chosen = summarize(f, chosen_cfg, w)
    chosen["upper95_wrong_ac_share"] = float(ubs[idx])

    f_legacy = features(cases, signals, use_alias_replacement=False, margin_over_distinct_outputs=False)
    legacy = summarize(f_legacy, LEGACY, w)
    legacy_thr_new_logic = summarize(f, GateConfig(0.90, 0.70, 0.05), w)

    RES.mkdir(parents=True, exist_ok=True)
    with open(RES / f"dev_sweep_{args.backend}.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["sim", "conf", "margin", *COUNT_KEYS, *rows[0][2].keys(), "upper95_wrong_ac_share"])
        for (g, tot, r), ub in zip(rows, ubs):
            wr.writerow([g.sim, g.conf, g.margin, *[int(tot[k]) for k in COUNT_KEYS],
                         *[f"{v:.6f}" for v in r.values()], f"{ub:.6f}"])

    # Extra operating points: the most permissive grid point under several point-estimate risk caps.
    extra = []
    for cap in (0.01, 0.05, 0.10):
        cand = [i for i, r in enumerate(rows) if r[1]["ac"] > 0 and r[2]["wrong_ac_share"] <= cap]
        if cand:
            j = max(cand, key=lambda i: (rows[i][2]["auto_correct_rate"], rows[i][0].sim, rows[i][0].conf, rows[i][0].margin))
            extra.append((f"max coverage with point wrong-AC share ≤ {cap:.0%}", summarize(f, rows[j][0], w)))
    points = [("legacy (legacy logic + thresholds)", legacy),
              ("legacy thresholds, fixed logic", legacy_thr_new_logic),
              ("**chosen by rule**", chosen)] + extra
    (RES / f"dev_operating_points_{args.backend}.md").write_text(
        f"# DEV operating points ({args.backend} backend)\n\nGenerated by `scripts/gate_eval/sweep.py`. "
        f"Brackets: 95% case-level bootstrap interval ({N_BOOT} resamples, seed {BOOT_SEED}).\n\n" + table(points),
        encoding="utf-8")

    # Descriptive only (not used for selection): how the fixed review threshold
    # (0.80, legacy) splits non-auto-corrected candidates into review vs ignored.
    rt_lines = ["| review threshold | review rate | ignored rate | correctable left silent |", "|---|---|---|---|"]
    for rt in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        g2 = GateConfig(chosen_cfg.sim, chosen_cfg.conf, chosen_cfg.margin, review=rt)
        s2 = summarize(f, g2, w)["rates"]
        rt_lines.append(f"| {rt:.2f}{' (used)' if rt == 0.80 else ''} | {pct(s2['review_rate'])} | "
                        f"{pct(s2['ignored_rate'])} | {pct(s2['correctable_left_silent'])} |")
    (RES / f"dev_review_threshold_{args.backend}.md").write_text(
        f"# Review-threshold sensitivity on DEV ({args.backend} backend), at the chosen auto-correct thresholds\n\n"
        "Descriptive only; the review threshold stays at the legacy 0.80. It does not change what is "
        "auto-corrected, only whether a non-auto-corrected candidate is sent to review or silently ignored.\n\n"
        + "\n".join(rt_lines) + "\n", encoding="utf-8")

    sel = dict(backend=args.backend, rule=RULE,
               rule_caveat=("The percentile bootstrap interval of wrong_ac_share is [0, 0] whenever no wrong "
                            "auto-correction is observed, so the rule cannot reject zero-error configurations. "
                            "The exact binomial (Clopper-Pearson) interval is reported alongside."), grid=dict(sim=SIM_GRID.tolist(), conf=CONF_GRID.tolist(),
               margin=MARGIN_GRID.tolist()), n_configs=len(rows), rule_satisfied=qualified,
               configs_satisfying_rule=int((ubs <= MAX_UB).sum()), chosen=chosen, legacy=legacy,
               legacy_thresholds_fixed_logic=legacy_thr_new_logic,
               bootstrap=dict(n=N_BOOT, seed=BOOT_SEED, unit="case", interval="2.5/97.5 percentile"))
    (RES / f"dev_selection_{args.backend}.json").write_text(json.dumps(sel, indent=2) + "\n", encoding="utf-8")
    plot(rows, chosen, legacy["rates"], RES / f"risk_coverage_dev_{args.backend}.png", args.backend)

    g = chosen["config"]
    print(f"grid points: {len(rows)}; satisfying rule: {sel['configs_satisfying_rule']}")
    print(f"chosen: sim={g['sim']:.2f} conf={g['conf']:.2f} margin={g['margin']:.3f} (rule satisfied: {qualified})")
    print(table(points))


if __name__ == "__main__":
    main()
