"""Signal collection: rate-limit parsing and checkpoint resume (offline backend)."""

import json
from pathlib import Path

from backend.gate_eval import signals
from backend.gate_eval.signals import _retry_after, collect

ROOT = Path(__file__).resolve().parents[2]


def test_retry_after_parses_groq_formats():
    assert _retry_after("Please try again in 120ms.") == 0.12
    assert _retry_after("Please try again in 41.152s.") == 41.152
    assert abs(_retry_after("Please try again in 1h13m26.4s.") - 4406.4) < 1e-9
    assert _retry_after("no hint") == 60.0


def test_checkpoint_resume_reuses_finished_cases(tmp_path, monkeypatch):
    doc = json.loads((ROOT / "eval_data/gate_eval/dev.json").read_text())
    doc["cases"] = doc["cases"][:3]
    split = tmp_path / "mini.json"
    split.write_text(json.dumps(doc))
    cp = tmp_path / "cp.json"
    full = collect(split, "local", checkpoint=cp)
    assert cp.exists() and len(json.loads(cp.read_text())["cases"]) == 3

    calls = []
    real = signals.collect_case
    monkeypatch.setattr(signals, "collect_case", lambda *a: calls.append(1) or real(*a))
    again = collect(split, "local", checkpoint=cp)
    assert calls == []                       # nothing re-extracted
    assert json.loads(json.dumps(again)) == json.loads(json.dumps(full))
