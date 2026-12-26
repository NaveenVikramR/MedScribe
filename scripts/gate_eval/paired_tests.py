"""
Paired significance tests between gates on the same candidates (POST-HOC).

    python scripts/gate_eval/paired_tests.py

Not pre-registered: added after the sealed runs, when writing up. It re-scores
the cached production signals of the sealed TEST and real-noise runs with the
frozen configurations; no extraction, no threshold change, no relabelling.
Recorded under "post_hoc_analyses" in results/test_ledger.json.

Every gate judges the same candidates (393 on TEST, 270 on real noise), so the
comparisons are paired. Stated before computing:

* Primary comparison: raw_span_full vs chosen (0.92 / 0.85 / 0.00), on
  production TEST.
* Secondary comparisons: raw_span_full vs legacy, vs the LLM correcting
  directly, and vs the edit-distance corrector; all comparisons also on the
  real-noise set. Holm-adjusted p-values are given across the secondary
  tests of each endpoint.
* Endpoints, per candidate:
  - wrong auto-correction (the harm the gate exists to prevent);
  - correct auto-correction (the work the gate gives up).
* Tests:
  - exact McNemar test on the discordant candidates (two-sided). It treats
    candidates as independent.
  - case-level paired bootstrap (2000 resamples, seed 0, the same scheme as
    every other interval in this study) of the difference in wrong
    auto-corrections, correct auto-corrections and wrong-AC share. This
    respects clustering within transcripts.

A significant drop in wrong edits says the raw-span gate is better at
avoiding them. It does not mean either gate meets the 3% target.
"""

from __future__ import annotations

import datetime
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.gate_eval.baselines import edit_distance_features, llm_direct_features  # noqa: E402
from backend.gate_eval.scoring import LEGACY, GateConfig, actions, bootstrap_weights, features  # noqa: E402

DIR = ROOT / "eval_data" / "gate_eval"
RES = DIR / "results"
N_BOOT, SEED = 2000, 0


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def variants(split: str):
    cases = json.loads((DIR / f"{split}.json").read_text())["cases"]
    signals = json.loads((DIR / "signals" / f"{split}_production.json").read_text())["cases"]
    sel = json.loads((RES / "dev_selection_production.json").read_text())["chosen"]["config"]
    raw = json.loads((RES / "dev_selection_production_rawspan.json").read_text())["variants"]
    f_raw = features(cases, signals, raw_span=True)
    f_leg = features(cases, signals, use_alias_replacement=False, margin_over_distinct_outputs=False)
    v = {
        "raw_span_full": (f_raw, GateConfig(**raw["raw_span_full"]["config"])),
        "chosen": (f_raw, GateConfig(sel["sim"], sel["conf"], sel["margin"])),
        "legacy": (f_leg, LEGACY),
        "llm_direct": (llm_direct_features(cases, signals), GateConfig(0.0, -1.0, -1.0, review=2.0)),
        "edit_distance": (edit_distance_features(cases, signals), GateConfig(**raw["edit_distance"]["config"])),
    }
    if split == "primock":  # phonetic baseline is a pre-registered variant only here (docs/PHONETIC_PRIMOCK_PLAN.md)
        from backend.gate_eval.baselines import phonetic_corrector
        ph = json.loads((RES / "dev_selection_production_phonetic.json").read_text())["variants"]["phonetic"]["config"]
        v["phonetic"] = (edit_distance_features(cases, signals, corrector=phonetic_corrector()), GateConfig(**ph))
    out = {}
    for name, (f, cfg) in v.items():
        m = actions(f, cfg)["corrected"]
        out[name] = dict(case=f.case_index, wrong=m & ~f.ac_ok, correct=m & f.ac_ok, n_cases=f.n_cases)
    n = {len(o["case"]) for o in out.values()}
    assert len(n) == 1 and all((o["case"] == out["raw_span_full"]["case"]).all() for o in out.values()), \
        "variants must score the same candidates in the same order"
    return out


def compare(a: dict, b: dict, w: np.ndarray) -> dict:
    """a = raw_span_full, b = comparator. Differences are a minus b."""
    res = {}
    per_case = lambda mask: np.bincount(a["case"][mask], minlength=a["n_cases"]).astype(float)  # noqa: E731
    boot = {}
    for ep in ("wrong", "correct"):
        only_a = int((a[ep] & ~b[ep]).sum())
        only_b = int((b[ep] & ~a[ep]).sum())
        ra, rb = w @ per_case(a[ep]), w @ per_case(b[ep])
        boot[ep] = (ra, rb)
        d = ra - rb
        res[ep] = dict(raw_span_full=int(a[ep].sum()), comparator=int(b[ep].sum()),
                       only_raw_span_full=only_a, only_comparator=only_b,
                       mcnemar_p=mcnemar_exact(only_a, only_b),
                       diff=int(a[ep].sum() - b[ep].sum()),
                       diff_boot95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    (wa, wb), (ca, cb) = boot["wrong"], boot["correct"]
    sa = np.divide(wa, wa + ca, out=np.zeros_like(wa), where=(wa + ca) > 0)
    sb = np.divide(wb, wb + cb, out=np.zeros_like(wb), where=(wb + cb) > 0)
    acs_a, acs_b = res["wrong"]["raw_span_full"] + res["correct"]["raw_span_full"], \
        res["wrong"]["comparator"] + res["correct"]["comparator"]
    res["wrong_ac_share"] = dict(
        raw_span_full=res["wrong"]["raw_span_full"] / acs_a if acs_a else 0.0,
        comparator=res["wrong"]["comparator"] / acs_b if acs_b else 0.0,
        diff_boot95=[float(np.percentile(sa - sb, 2.5)), float(np.percentile(sa - sb, 97.5))])
    res["wrong_ac_share"]["diff"] = res["wrong_ac_share"]["raw_span_full"] - res["wrong_ac_share"]["comparator"]
    return res


def fmt_p(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def main() -> None:
    out = dict(note="POST-HOC paired tests on cached signals of sealed runs; frozen configs; no relabelling.",
               primary="raw_span_full vs chosen, production TEST", n_boot=N_BOOT, seed=SEED, splits={})
    md = ["# Paired significance tests between gates (production backend, POST-HOC)\n",
          "Generated by `scripts/gate_eval/paired_tests.py`. Not pre-registered. It re-scores the cached "
          "signals of the sealed runs with the frozen configurations. Every gate judges the same candidates, "
          "so the tests are paired. McNemar: exact, on discordant candidates (treats candidates as "
          "independent). Bootstrap: case-level paired, 2000 resamples, seed 0; differences are "
          "raw_span_full minus the comparator. Holm adjustment is across the three secondary comparisons "
          "of each endpoint within a split (three on TEST and real noise; four on PriMock57, where the phonetic baseline is a pre-registered variant).\n"]
    splits = ["test", "realnoise"] + (["primock"] if (DIR / "signals" / "primock_production.json").exists() else [])
    for split in splits:
        v = variants(split)
        w = bootstrap_weights(v["raw_span_full"]["n_cases"], N_BOOT, SEED)
        sec = [n for n in v if n not in ("raw_span_full", "chosen")]
        comps = {name: compare(v["raw_span_full"], v[name], w) for name in ["chosen", *sec]}
        for ep in ("wrong", "correct"):
            adj = holm([comps[n][ep]["mcnemar_p"] for n in sec])
            for n, p in zip(sec, adj):
                comps[n][ep]["mcnemar_p_holm"] = p
        out["splits"][split] = dict(n_candidates=int(len(v["raw_span_full"]["case"])),
                                    n_cases=int(v["raw_span_full"]["n_cases"]), comparisons=comps)
        title = {"test": "TEST (sealed)", "realnoise": "Real ASR/OCR noise", "primock": "PriMock57 real speech"}[split]
        md.append(f"\n## {title} — "
                  f"{len(v['raw_span_full']['case'])} candidates, {v['raw_span_full']['n_cases']} cases\n")
        md.append("| raw_span_full vs | endpoint | raw_span_full | comparator | only raw_span_full | only comparator "
                  "| difference [paired bootstrap 95%] | McNemar p | Holm p |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for n, r in comps.items():
            label = n + (" (primary)" if n == "chosen" and split in ("test", "primock") else "")
            for ep, nice in (("wrong", "wrong auto-corrections"), ("correct", "correct auto-corrections")):
                e = r[ep]
                md.append(f"| {label} | {nice} | {e['raw_span_full']} | {e['comparator']} | {e['only_raw_span_full']} "
                          f"| {e['only_comparator']} | {e['diff']:+d} [{e['diff_boot95'][0]:+.0f}, {e['diff_boot95'][1]:+.0f}] "
                          f"| {fmt_p(e['mcnemar_p'])} | {fmt_p(e['mcnemar_p_holm']) if 'mcnemar_p_holm' in e else '—'} |")
            s = r["wrong_ac_share"]
            md.append(f"| {label} | wrong-AC share | {100 * s['raw_span_full']:.1f}% | {100 * s['comparator']:.1f}% "
                      f"| | | {100 * s['diff']:+.1f} pp [{100 * s['diff_boot95'][0]:+.1f}, {100 * s['diff_boot95'][1]:+.1f}] | | |")
    (RES / "paired_tests_production.json").write_text(json.dumps(out, indent=2) + "\n")
    (RES / "paired_tests_production.md").write_text("\n".join(md) + "\n")

    ledger_p = RES / "test_ledger.json"
    ledger = json.loads(ledger_p.read_text())
    entry = dict(backend="production", script="scripts/gate_eval/paired_tests.py",
                 timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                 splits=["test", "realnoise"],
                 note="post-hoc paired tests (exact McNemar, case-level paired bootstrap) on cached signals; "
                      "frozen configs; no thresholds or labels changed")
    if not any(e.get("script") == entry["script"] for e in ledger.get("post_hoc_analyses", [])):
        ledger.setdefault("post_hoc_analyses", []).append(entry)
        ledger_p.write_text(json.dumps(ledger, indent=2) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
