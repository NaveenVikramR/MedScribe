"""Scoring/replay correctness: the vectorised sweep must agree with the real engine."""

import json
import random
from pathlib import Path

import numpy as np
import pytest

from backend.gate_eval.scoring import (
    LEGACY, GateConfig, ac_is_correct, actions, clopper_pearson, decide, features, link_item, outcome,
    per_case_counts,
)
from backend.gate_eval.signals import collect_case, local_backend

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def dev_sample():
    dev = json.loads((ROOT / "eval_data/gate_eval/dev.json").read_text())["cases"][:40]
    ex, ident, ret = local_backend()
    signals = {c["case_id"]: collect_case(c["noisy_transcript"], ex, ident, ret) for c in dev}
    return dev, signals


def _engine_counts(cases, signals, cfg):
    tot = dict(ac=0, correct=0, wrong=0, review=0, ignored=0, gated=0)
    for case in cases:
        for rec in signals[case["case_id"]]:
            action, written = decide(rec, cfg)
            o = outcome(rec, link_item(case, rec), action, written)
            if o == "no_change":
                continue
            tot["gated"] += 1
            tot["ac"] += o in ("correct_ac", "wrong_ac")
            tot["correct"] += o == "correct_ac"
            tot["wrong"] += o == "wrong_ac"
            tot["review"] += o == "review"
            tot["ignored"] += o == "ignored"
    return tot


def test_vectorised_replay_matches_engine(dev_sample):
    cases, signals = dev_sample
    rng = random.Random(7)
    cfgs = [GateConfig(round(rng.uniform(0.4, 1.0), 2), round(rng.choice([0, .3, .45, .5, .7, .9]), 2),
                       rng.choice([0, .01, .05, .2])) for _ in range(25)]
    cfgs.append(GateConfig(0.0, 0.0, -1.0))  # no gate at all
    for cfg in cfgs:
        f = features(cases, signals)
        pc = per_case_counts(f, cfg)
        vec = {k: int(pc[k].sum()) for k in ("ac", "correct", "wrong", "review", "ignored", "gated")}
        assert vec == _engine_counts(cases, signals, cfg), cfg


def test_legacy_flags_replay_matches_engine(dev_sample):
    cases, signals = dev_sample
    f = features(cases, signals, use_alias_replacement=False, margin_over_distinct_outputs=False)
    pc = per_case_counts(f, LEGACY)
    vec = {k: int(pc[k].sum()) for k in ("ac", "correct", "wrong", "review", "ignored", "gated")}
    assert vec == _engine_counts(cases, signals, LEGACY)


def test_partial_span_or_unaccepted_output_is_wrong():
    item = {"raw_span": "metfor min", "accept": ["Metformin", "Metformin Hcl"], "start": 0}
    assert ac_is_correct({"raw_term": "metfor min"}, item, "Metformin Hcl")
    assert not ac_is_correct({"raw_term": "metfor"}, item, "Metformin")            # partial span
    assert not ac_is_correct({"raw_term": "metfor min"}, item, "Sitagliptin Metformin HCL")  # combo
    assert not ac_is_correct({"raw_term": "relax"}, None, "Enalapril")               # spurious


def test_link_item_uses_offsets():
    case = {"items": [{"item_id": "a", "raw_span": "lisenopril", "start": 10}]}
    assert link_item(case, {"spans": [(10, 20)]})["item_id"] == "a"
    assert link_item(case, {"spans": [(0, 5)]}) is None


def test_engine_branches_are_mirrored_exactly():
    from backend.gate_eval.scoring import Features
    f = Features(case_index=np.zeros(4, int), sim=np.array([0.95, 0.95, 0.95, 0.85]),
                 conf=np.array([0.9, 0.9, 0.3, 0.9]), margin=np.array([0.3, 0.01, 0.3, 0.3]),
                 has_matches=np.ones(4, bool), ac_ok=np.ones(4, bool), on_correctable=np.ones(4, bool),
                 linked_correctable=np.ones(4, bool), n_cases=1, correctable_per_case=np.array([4.0]))
    m = actions(f, GateConfig(0.90, 0.70, 0.05))
    assert m["corrected"].tolist() == [True, False, False, False]
    assert m["review_required"].tolist() == [False, True, False, False]
    assert m["flagged"].tolist() == [False, False, True, True]


def test_clopper_pearson_known_values():
    lo, hi = clopper_pearson(0, 33)
    assert lo == 0 and hi == pytest.approx(0.1058, abs=1e-3)
    lo, hi = clopper_pearson(5, 100)
    assert lo == pytest.approx(0.0164, abs=1e-3) and hi == pytest.approx(0.1128, abs=1e-3)


def test_ablation_variants_disable_gates(dev_sample):
    from backend.gate_eval.ablations import at_operating_point
    from backend.gate_eval.scoring import bootstrap_weights, summarize
    cases, signals = dev_sample
    f = features(cases, signals)
    w = bootstrap_weights(f.n_cases, 50, 0)
    variants = dict(at_operating_point(GateConfig(0.87, 0.45, 0.20)))
    none = summarize(f, variants["no gate (auto-correct every retrieved match)"], w)["counts"]
    sim_only = summarize(f, variants["similarity only"], w)["counts"]
    full = summarize(f, variants["similarity + confidence + margin (chosen)"], w)["counts"]
    # removing gates can only add auto-corrections
    assert none["ac"] >= sim_only["ac"] >= full["ac"]
    assert none["review"] == 0


def test_item_outcomes_cover_every_item(dev_sample):
    from backend.gate_eval.scoring import item_outcomes
    cases, signals = dev_sample
    items, spurious = item_outcomes(cases, signals, GateConfig(0.87, 0.45, 0.20))
    assert len(items) == sum(len(c["items"]) for c in cases)
    assert {o for _, _, o, _ in items} <= {"correct_ac", "wrong_ac", "review", "ignored", "no_change", "not_extracted"}
    # already-correct dictionary terms are identity-protected or not extracted, never changed
    assert all(o in ("no_change", "not_extracted") for _, it, o, _ in items if it["label_type"] == "already_correct")


def test_clopper_pearson_large_n_and_known_values():
    from backend.gate_eval.scoring import clopper_pearson
    lo, hi = clopper_pearson(0, 34)
    assert lo == 0.0 and abs(hi - 0.1028) < 1e-3          # 1 - 0.025**(1/34)
    lo, hi = clopper_pearson(2800, 3900)                   # used to overflow
    assert 0.70 < lo < 0.718 < hi < 0.74


# ── Raw-span gate and baselines (docs/RAW_SPAN_GATE_PLAN.md) ─────────────────

@pytest.fixture(scope="module")
def dev_production():
    dev = json.loads((ROOT / "eval_data/gate_eval/dev.json").read_text())["cases"]
    sig = json.loads((ROOT / "eval_data/gate_eval/signals/dev_production.json").read_text())["cases"]
    return dev, sig


def test_raw_span_replay_matches_engine(dev_production):
    cases, signals = dev_production
    f = features(cases, signals, raw_span=True)
    rng = random.Random(11)
    cfgs = [GateConfig(round(rng.uniform(0.6, 1.0), 2), rng.choice([-1.0, 0.0, 0.5, 0.8]), rng.choice([-1.0, 0.0, 0.05]),
                       raw_sim=rng.choice([-1.0, 0.5, 0.6, 0.75, 0.9]), raw_margin=rng.choice([-1.0, 0.0, 0.1, 0.2]))
            for _ in range(15)]
    for cfg in cfgs:
        pc = per_case_counts(f, cfg)
        vec = {k: int(pc[k].sum()) for k in ("ac", "correct", "wrong", "review", "ignored", "gated")}
        assert vec == _engine_counts(cases, signals, cfg), cfg


def test_raw_span_gate_off_changes_nothing(dev_production):
    cases, signals = dev_production
    a, b = features(cases, signals), features(cases, signals, raw_span=True)
    cfg = GateConfig(0.92, 0.85, 0.0)
    assert {k: v.sum() for k, v in per_case_counts(a, cfg).items()} == \
           {k: v.sum() for k, v in per_case_counts(b, cfg).items()}


def test_raw_span_gate_can_only_remove_auto_corrections(dev_production):
    cases, signals = dev_production
    f = features(cases, signals, raw_span=True)
    base = actions(f, GateConfig(0.9, 0.5, 0.0))
    gated = actions(f, GateConfig(0.9, 0.5, 0.0, raw_sim=0.7, raw_margin=0.1))
    assert not (gated["corrected"] & ~base["corrected"]).any()
    # what the raw-span gate rejects goes to review, never silently ignored
    assert ((base["corrected"] & ~gated["corrected"]) <= gated["review_required"]).all()


def test_llm_direct_baseline_counts(dev_production):
    from backend.gate_eval.baselines import llm_direct_features
    from backend.gate_eval.lexicon import norm
    cases, signals = dev_production
    f = llm_direct_features(cases, signals)
    pc = per_case_counts(f, GateConfig(0.0, -1.0, -1.0, review=2.0))
    edits = sum(1 for c in cases for r in signals[c["case_id"]]
                if not r["identity"] and r["normalized_term"].strip() and norm(r["normalized_term"]) != norm(r["raw_term"]))
    assert pc["ac"].sum() == edits and pc["review"].sum() == 0
