"""
The single TEST-set run for the final report.

    python scripts/gate_eval/final_test_run.py --backend local --dry-run-on-dev   # rehearse on DEV, no ledger
    python scripts/gate_eval/final_test_run.py --backend local                    # the one real run

Uses the thresholds chosen on DEV (results/dev_selection_<backend>.json) and
the ablation configs re-tuned on DEV (results/dev_ablations_<backend>.json).
Nothing is tuned here. Every real run is appended to results/test_ledger.json;
a second run for the same backend is refused unless --force-rerun "<reason>"
is given, and that reason is recorded in the ledger and must be reported.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess

import numpy as np
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.gate_eval.ablations import summarize_all, table as ablation_table  # noqa: E402
from backend.gate_eval.scoring import (  # noqa: E402
    LEGACY, GateConfig, bootstrap_weights, features, item_outcomes, summarize,
)
from backend.gate_eval.signals import collect  # noqa: E402

DIR = ROOT / "eval_data" / "gate_eval"
RES = DIR / "results"
LEDGER = RES / "test_ledger.json"
N_BOOT, BOOT_SEED = 2000, 0
OUTCOMES = ["correct_ac", "wrong_ac", "review", "ignored", "no_change", "not_extracted"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _lexicon_fingerprint() -> dict:
    """Which dictionary the scoring, raw-span rival index and baselines used."""
    from backend.gate_eval.lexicon import DICTIONARY_PATH, get_lexicon
    lex = get_lexicon()
    return dict(dictionary_sha256=sha(DICTIONARY_PATH), surfaces=len(lex.surfaces), manual_aliases=False)


def medication_rows(cases, signals, variants: dict) -> dict:
    """Counts restricted to gated candidates linked to a medication item (PriMock57 plan)."""
    from backend.gate_eval.scoring import actions, link_item
    med = np.array([bool((it := link_item(c, r)) and it.get("category") == "medication")
                    for c in cases for r in signals[c["case_id"]] if not r["identity"]])
    n_corr = sum(1 for c in cases for it in c["items"] if it.get("category") == "medication" and it["label_type"] == "correctable")
    out = {}
    for name, (feat, cfg) in variants.items():
        m = actions(feat, cfg)["corrected"] & med
        out[name] = dict(candidates=int(med.sum()), ac=int(m.sum()), wrong=int((m & ~feat.ac_ok).sum()),
                         correctable=n_corr, fixed=int((m & feat.on_correctable).sum()))
    return out


def breakdown_table(rows) -> str:
    by = defaultdict(Counter)
    for _, it, o, _ in rows:
        by[it["label_type"]][o] += 1
    out = ["| label type | items | " + " | ".join(OUTCOMES) + " |", "|---|---|" + "---|" * len(OUTCOMES)]
    for lt in sorted(by):
        c = by[lt]
        out.append(f"| {lt} | {sum(c.values())} | " + " | ".join(str(c[o]) for o in OUTCOMES) + " |")
    tot = Counter()
    for c in by.values():
        tot.update(c)
    out.append(f"| **all** | {sum(tot.values())} | " + " | ".join(str(tot[o]) for o in OUTCOMES) + " |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="local", choices=["local", "production"])
    ap.add_argument("--dry-run-on-dev", action="store_true")
    ap.add_argument("--force-rerun", metavar="REASON")
    ap.add_argument("--replay", action="store_true",
                    help="recompute the outputs of a run already in the ledger from its cached signals: "
                         "no extraction, no ledger entry; timestamp and git hash are kept from the original output")
    ap.add_argument("--split", default="test", choices=["test", "confirm", "realnoise", "primock"],
                    help="confirm = the pre-registered confirmation set (docs/CONFIRMATION_PLAN.md)")
    args = ap.parse_args()

    import importlib.util
    spec = importlib.util.spec_from_file_location("validate_labels", ROOT / "scripts/gate_eval/validate_labels.py")
    vl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vl)
    errors, _ = vl.validate_all()
    if errors:
        sys.exit(f"label validation failed ({len(errors)} errors); refusing to run")

    split = "dev" if args.dry_run_on_dev else args.split
    sealed = split in ("test", "confirm", "realnoise", "primock")
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {"runs": []}
    if sealed:
        prior = [r for r in ledger["runs"] if r["backend"] == args.backend and r.get("split", "test") == split]
        if args.replay and not prior:
            sys.exit(f"--replay: no {split.upper()} run for backend={args.backend} in the ledger")
        if prior and not args.force_rerun and not args.replay:
            sys.exit(f"{split.upper()} already run for backend={args.backend} at {prior[0]['timestamp']}; refusing. "
                     "Use --force-rerun '<reason>' only with a documented reason.")

    sel_path = RES / f"dev_selection_{args.backend}.json"
    abl_path = RES / f"dev_ablations_{args.backend}.json"
    sel, abl = json.loads(sel_path.read_text()), json.loads(abl_path.read_text())
    c = sel["chosen"]["config"]
    chosen = GateConfig(c["sim"], c["conf"], c["margin"])
    retuned = {n: (GateConfig(**{k: v["config"][k] for k in ("sim", "conf", "margin")}), v["rule_satisfied"])
               for n, v in abl["retuned_configs"].items()}

    split_path = DIR / f"{split}.json"
    tag_split = split + ("_dryrun" if args.dry_run_on_dev else "")
    if args.replay:
        sig = json.loads((DIR / "signals" / f"{split}_{args.backend}.json").read_text())
        if sig["split_sha256"] != sha(split_path):
            sys.exit("--replay: cached signals were collected on a different split file")
    else:
        sig = collect(split_path, args.backend, checkpoint=DIR / "signals" / "partial" / f"{tag_split}_{args.backend}.json")
    cases = json.loads(split_path.read_text())["cases"]
    signals = sig["cases"]
    if sealed and not args.replay:
        (DIR / "signals" / f"{split}_{args.backend}.json").write_text(json.dumps(sig, indent=1, ensure_ascii=False) + "\n")

    f = features(cases, signals)
    f_legacy = features(cases, signals, use_alias_replacement=False, margin_over_distinct_outputs=False)
    w = bootstrap_weights(f.n_cases, N_BOOT, BOOT_SEED)
    s_chosen = summarize(f, chosen, w)
    s_legacy = summarize(f_legacy, LEGACY, w)
    s_legacy_thr = summarize(f, GateConfig(0.90, 0.70, 0.05), w)
    abl_res = summarize_all(f, f_legacy, w, chosen, retuned)
    # Raw-span gate and baselines, frozen on DEV (docs/RAW_SPAN_GATE_PLAN.md), if selected for this backend.
    raw_path = RES / f"dev_selection_{args.backend}_rawspan.json"
    raw_res, raw_items = None, None
    if raw_path.exists():
        from backend.gate_eval.baselines import (edit_distance_features, llm_direct_features,
                                                 llm_direct_on_identity_protected)
        raw_sel = json.loads(raw_path.read_text())["variants"]
        f_raw = features(cases, signals, raw_span=True)
        feats = dict(raw_span_full=f_raw, raw_span_only=f_raw, confidence_only=f,
                     edit_distance=edit_distance_features(cases, signals))
        raw_res = {}
        for name, v in raw_sel.items():
            if name == "llm_direct":
                raw_res[name] = summarize(llm_direct_features(cases, signals), GateConfig(0.0, -1.0, -1.0, review=2.0), w)
                raw_res[name]["identity_protected"] = llm_direct_on_identity_protected(cases, signals)
            else:
                raw_res[name] = summarize(feats[name], GateConfig(**v["config"]), w)
        raw_items = item_outcomes(cases, signals, GateConfig(**raw_sel["raw_span_full"]["config"]))
    # Phonetic baseline (docs/PHONETIC_PRIMOCK_PLAN.md): added after TEST and real noise were run, so it is a
    # frozen variant only on splits run after it (primock); for the older splits see phonetic_baseline.py.
    ph_path = RES / f"dev_selection_{args.backend}_phonetic.json"
    med_rows = None
    if raw_res is not None and split == "primock" and ph_path.exists():
        from backend.gate_eval.baselines import phonetic_corrector
        ph_cfg = GateConfig(**json.loads(ph_path.read_text())["variants"]["phonetic"]["config"])
        f_ph = edit_distance_features(cases, signals, corrector=phonetic_corrector())
        raw_res["phonetic"] = summarize(f_ph, ph_cfg, w)
        feats.update(phonetic=f_ph)
        med_rows = medication_rows(cases, signals, dict(
            legacy=(f_legacy, LEGACY), chosen=(f, chosen),
            **{n: (feats[n] if n != "llm_direct" else llm_direct_features(cases, signals),
                   GateConfig(0.0, -1.0, -1.0, review=2.0) if n == "llm_direct" else
                   (ph_cfg if n == "phonetic" else GateConfig(**raw_sel[n]["config"])))
               for n in [*raw_sel, "phonetic"]}))
    items_chosen, spur_chosen = item_outcomes(cases, signals, chosen)
    items_legacy, spur_legacy = item_outcomes(cases, signals, LEGACY)

    def wrong_list(items, spur):
        out = [dict(case_id=cid, raw=it["raw_span"], written=wr, label_type=it["label_type"], gold=it["gold"])
               for cid, it, o, wr in items if o == "wrong_ac"]
        out += [dict(case_id=cid, raw=rec["raw_term"], written=wr, label_type="(not a labeled item)", gold=None)
                for cid, rec, o, wr in spur if o == "wrong_ac"]
        return out

    dose = [(cid, it, o) for cid, it, o, _ in items_chosen if it["label_type"] == "dose_unit"]
    result = dict(
        backend=args.backend, extractor_model=sig.get("extractor_model"), split=split, split_sha256=sha(split_path), git_head=git_head(),
        dev_selection_sha256=sha(sel_path), dev_ablations_sha256=sha(abl_path),
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        n_cases=len(cases), n_items=sum(len(c["items"]) for c in cases),
        n_candidates=sum(len(v) for v in signals.values()),
        evaluation_lexicon=_lexicon_fingerprint(),
        chosen=s_chosen, legacy=s_legacy, legacy_thresholds_fixed_logic=s_legacy_thr, ablations=abl_res,
        wrong_auto_corrections_chosen=wrong_list(items_chosen, spur_chosen),
        wrong_auto_corrections_legacy=wrong_list(items_legacy, spur_legacy),
        dose_unit_items=dict(total=len(dose), outcomes=dict(Counter(o for _, _, o in dose))),
    )
    if raw_res is not None:
        result.update(dev_selection_rawspan_sha256=sha(raw_path), raw_span_and_baselines=raw_res,
                      wrong_auto_corrections_raw_span_full=wrong_list(*raw_items))
    if med_rows is not None:
        result.update(dev_selection_phonetic_sha256=sha(ph_path), medications_only=med_rows)
    tag = f"{split}_{args.backend}" + ("_dryrun" if args.dry_run_on_dev else "")
    if args.replay:
        orig = json.loads((RES / f"final_{tag}.json").read_text())
        for k in ("timestamp", "git_head", "dev_selection_sha256", "dev_ablations_sha256", "dev_selection_rawspan_sha256",
                  "dev_selection_phonetic_sha256"):
            if k in orig:
                result[k] = orig[k]
    (RES / f"final_{tag}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    import importlib.util as iu
    sp = iu.spec_from_file_location("sweep", ROOT / "scripts/gate_eval/sweep.py")
    sweep = iu.module_from_spec(sp)
    sp.loader.exec_module(sweep)
    md = [f"# Final run on {split.upper()} ({args.backend} backend)\n",
          f"Generated by `scripts/gate_eval/final_test_run.py` at {result['timestamp']} (git {result['git_head'][:10]}). "
          + (f"Extraction LLM: `{result['extractor_model']}`. " if result["extractor_model"] else "") +
          f"{result['n_cases']} cases, {result['n_items']} labeled items, {result['n_candidates']} extracted candidates. "
          f"Thresholds were fixed on DEV before this run. Brackets: 95% case-level bootstrap ({N_BOOT} resamples).\n",
          "## Old vs new\n", sweep.table([("legacy (legacy logic + 0.90 / 0.70 / 0.05)", s_legacy),
                                          ("legacy thresholds, fixed logic", s_legacy_thr),
                                          ("**new: DEV-chosen thresholds, fixed logic**", s_chosen)]),
          "\n## Ablations (a): gates removed from the chosen operating point\n", ablation_table(abl_res["at_operating_point"]),
          "\n## Ablations (b): each gate subset with thresholds re-tuned on DEV\n", ablation_table(abl_res["retuned"]),
          "\n## Outcome per labeled item, chosen thresholds\n", breakdown_table(items_chosen),
          "\n## Outcome per labeled item, legacy\n", breakdown_table(items_legacy),
          f"\nCandidates that match no labeled item: {len(spur_chosen)}; auto-corrected at chosen thresholds: "
          f"{sum(1 for x in spur_chosen if x[2] == 'wrong_ac')}; legacy: {sum(1 for x in spur_legacy if x[2] == 'wrong_ac')}.\n",
          f"\nDose/unit errors (8 vs 80, mg vs mcg, missing unit): {len(dose)} items; outcomes {dict(Counter(o for _, _, o in dose))}. "
          "The term gate has no dose logic, so these pass through unflagged.\n",
          *([] if raw_res is None else [
              "\n## Raw-span gate and baselines (frozen on DEV, docs/RAW_SPAN_GATE_PLAN.md)\n",
              sweep.table([(n + (f" (raw_sim {s['config']['raw_sim']:.2f}, raw_margin {s['config']['raw_margin']:.2f})"
                                 if s["config"].get("raw_sim", -1) >= 0 or s["config"].get("raw_margin", -1) >= 0 else ""), s)
                           for n, s in raw_res.items()]),
              f"\nllm_direct on identity-protected candidates: {raw_res['llm_direct']['identity_protected']}\n",
              "\n## Outcome per labeled item, raw_span_full\n", breakdown_table(raw_items[0]),
              "\n## Every wrong auto-correction, raw_span_full\n",
              "| case | span | written | label type | gold |\n|---|---|---|---|---|\n" +
              "".join(f"| {x['case_id']} | {x['raw']} | {x['written']} | {x['label_type']} | {x['gold']} |\n"
                      for x in result["wrong_auto_corrections_raw_span_full"])]),
          *([] if med_rows is None else [
              "\n## Medications only (candidates linked to a medication item)\n",
              "| variant | candidates | auto-corrected | wrong | correctable items | fixed |\n|---|---|---|---|---|---|\n" +
              "".join(f"| {n} | {r['candidates']} | {r['ac']} | {r['wrong']} | {r['correctable']} | {r['fixed']} |\n"
                      for n, r in med_rows.items())]),
          "\n## Every wrong auto-correction, chosen thresholds\n",
          "| case | span | written | label type | gold |\n|---|---|---|---|---|\n" +
          "".join(f"| {x['case_id']} | {x['raw']} | {x['written']} | {x['label_type']} | {x['gold']} |\n"
                  for x in result["wrong_auto_corrections_chosen"]),
          "\n## Every wrong auto-correction, legacy\n",
          "| case | span | written | label type | gold |\n|---|---|---|---|---|\n" +
          "".join(f"| {x['case_id']} | {x['raw']} | {x['written']} | {x['label_type']} | {x['gold']} |\n"
                  for x in result["wrong_auto_corrections_legacy"])]
    (RES / f"final_{tag}.md").write_text("\n".join(md))

    if sealed and not args.replay:
        ledger["runs"].append(dict(backend=args.backend, split=split, extractor_model=result["extractor_model"], timestamp=result["timestamp"], git_head=result["git_head"],
                                   split_sha256=result["split_sha256"], chosen=asdict(chosen),
                                   dev_selection_sha256=result["dev_selection_sha256"],
                                   dev_selection_rawspan_sha256=result.get("dev_selection_rawspan_sha256"),
                                   **({"dev_selection_phonetic_sha256": result["dev_selection_phonetic_sha256"]}
                                      if "dev_selection_phonetic_sha256" in result else {}),
                                   forced_rerun_reason=args.force_rerun))
        LEDGER.write_text(json.dumps(ledger, indent=2) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
