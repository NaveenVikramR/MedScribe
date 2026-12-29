"""
Rebuild every result table and figure from committed data and cached signals, then check they match.

    python scripts/rebuild_all.py            # offline: no Groq, no Postgres, no audio models
    python scripts/rebuild_all.py --keep     # leave the regenerated files in place (default: restore committed ones)

Steps (all deterministic): legacy audit, corpus regeneration checks, label
validation, DEV sweeps / ablations for both backends (risk-coverage figures),
the raw-span / baseline and phonetic DEV selections, every ledgered sealed run replayed from
its cached signals (final_test_run.py --replay), errata sensitivity,
the post-hoc phonetic baseline and paired tests,
extractor-variance report, real-noise and PriMock57 labelling, and the RESULTS.md number
check. Afterwards every regenerated JSON is compared with the committed
version: counts must be identical and every float within 1e-9. Keys that
later code added with a disabled value (raw_sim / raw_margin = -1) are
ignored. PNGs are rebuilt but not compared byte-for-byte (matplotlib output
varies across versions).

Not rebuilt here, because they need the network, Postgres or audio models:
signal collection, real-noise synthesis (TTS/ASR/OCR), PriMock57 Whisper
transcription (primock.py transcribe) and the torvostat transcription. Their outputs are committed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GE = "scripts/gate_eval"
RES = "eval_data/gate_eval/results"

STEPS = [
    [f"{GE}/audit_legacy.py"],
    [f"{GE}/generate_corpus.py", "--check"],
    [f"{GE}/generate_corpus.py", "--confirm", "--check"],
    [f"{GE}/validate_labels.py"],
    [f"{GE}/sweep.py", "--backend", "local"],
    [f"{GE}/ablations.py", "--backend", "local"],
    [f"{GE}/sweep.py", "--backend", "production"],
    [f"{GE}/ablations.py", "--backend", "production"],
    [f"{GE}/sweep_raw_span.py", "--backend", "production"],
    [f"{GE}/sweep_phonetic.py"],
    [f"{GE}/final_test_run.py", "--backend", "local", "--split", "test", "--replay"],
    [f"{GE}/final_test_run.py", "--backend", "local", "--split", "confirm", "--replay"],
    [f"{GE}/final_test_run.py", "--backend", "production", "--split", "test", "--replay"],
    [f"{GE}/final_test_run.py", "--backend", "local", "--split", "realnoise", "--replay"],
    [f"{GE}/final_test_run.py", "--backend", "production", "--split", "realnoise", "--replay"],
    [f"{GE}/primock.py", "label"],
    [f"{GE}/final_test_run.py", "--backend", "local", "--split", "primock", "--replay"],
    [f"{GE}/final_test_run.py", "--backend", "production", "--split", "primock", "--replay"],
    [f"{GE}/phonetic_baseline.py"],
    [f"{GE}/errata_sensitivity.py", "--backend", "local"],
    [f"{GE}/paired_tests.py"],
    [f"{GE}/variance.py", "report"],
    [f"{GE}/real_noise.py", "label"],
    [f"{GE}/check_results_numbers.py"],
]
IGNORED_OFF_KEYS = {"raw_sim", "raw_margin"}
VOLATILE = {"git_head", "evaluation_lexicon"}  # evaluation_lexicon: added after some runs  # dev_selection_*_rawspan.json records the HEAD it was generated at


def same(a, b, path="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in set(a) | set(b):
            if k in VOLATILE:
                continue
            if k not in a or k not in b:
                v = a.get(k, b.get(k))
                if (k in IGNORED_OFF_KEYS and v == -1.0) or v is None:
                    continue
                out.append(f"{path}/{k}: only in {'new' if k in a else 'committed'}")
                continue
            out += same(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in same(x, y, f"{path}[{i}]")]
    if isinstance(a, float) or isinstance(b, float):
        try:
            return [] if abs(float(a) - float(b)) <= 1e-9 else [f"{path}: {a} vs {b}"]
        except (TypeError, ValueError):
            return [f"{path}: {a!r} vs {b!r}"]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def tracked_json() -> list[str]:
    out = subprocess.check_output(["git", "ls-files", RES, "eval_data/gate_eval/audit_legacy.json",
                                   "eval_data/gate_eval/realnoise.json", "eval_data/gate_eval/primock.json"], cwd=ROOT, text=True)
    return [p for p in out.split() if p.endswith(".json") and not p.endswith("test_ledger.json")
            and "torvostat_case" not in p]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    restore = tracked_json() + [p for p in subprocess.check_output(["git", "ls-files", RES], cwd=ROOT, text=True).split()
                                if p.endswith((".md", ".csv", ".png"))]
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", RES, "eval_data/gate_eval/audit_legacy.json",
                                     "eval_data/gate_eval/realnoise.json", "eval_data/gate_eval/primock.json"], cwd=ROOT, text=True).strip()
    if dirty:
        sys.exit("refusing to run: results have uncommitted changes (commit them first, so nothing is lost):\n" + dirty)
    for step in STEPS:
        print("$ python", " ".join(step), flush=True)
        r = subprocess.run([sys.executable, *step], cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-4000:])
            sys.exit(f"step failed: {' '.join(step)}")
    problems = {}
    for p in tracked_json():
        committed = json.loads(subprocess.check_output(["git", "show", f"HEAD:{p}"], cwd=ROOT))
        diffs = same(json.loads((ROOT / p).read_text()), committed)
        if diffs:
            problems[p] = diffs
    if not args.keep:
        # only files this script regenerates; never the ledger (replays do not write it)
        subprocess.run(["git", "checkout", "--", *restore], cwd=ROOT, check=True)
    if problems:
        for p, d in problems.items():
            print(f"MISMATCH {p}: {len(d)} difference(s), e.g. {d[:3]}")
        sys.exit(1)
    print(f"OK: {len(tracked_json())} result files reproduced (counts identical, floats within 1e-9).")


if __name__ == "__main__":
    main()
