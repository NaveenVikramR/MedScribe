"""
Independent label check: a second person reviews a random sample of labels by hand.

    python scripts/gate_eval/label_review.py sample   # writes eval_data/gate_eval/label_review/sheet.csv (once)
    python scripts/gate_eval/label_review.py score    # after the reviewer fills the sheet

The sample is 100 items drawn uniformly (seed 20261210) from the DEV and TEST
labels behind the headline results. The sheet shows each item in context with
its label. The reviewer fills `reviewer_verdict` (agree / disagree / unsure),
and for a disagreement the label type and accepted outputs they think are
right. The reviewer should not be the person who wrote the labels or the noise
models. `score` reports the observed label-error rate with an exact 95%
(Clopper-Pearson) interval, broken down by label type.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.gate_eval.scoring import clopper_pearson  # noqa: E402

DIR = ROOT / "eval_data" / "gate_eval"
OUT = DIR / "label_review"
SHEET = OUT / "sheet.csv"
SEED, N = 20261210, 100
COLS = ["n", "split", "case_id", "item_id", "context", "raw_span", "label_type", "gold", "accept",
        "reviewer_verdict", "reviewer_label_type", "reviewer_accept", "reviewer_notes"]


def context(text: str, start: int, end: int, width: int = 70) -> str:
    a, b = max(0, start - width), min(len(text), end + width)
    return ("…" if a else "") + text[a:start] + "[[" + text[start:end] + "]]" + text[end:b] + ("…" if b < len(text) else "")


def sample() -> None:
    if SHEET.exists():
        sys.exit(f"{SHEET} exists; the sample is drawn once. Delete it only if no review has started.")
    pool = []
    for split in ("dev", "test"):
        for c in json.loads((DIR / f"{split}.json").read_text())["cases"]:
            for it in c["items"]:
                pool.append((split, c, it))
    rng = random.Random(SEED)
    picked = rng.sample(pool, N)
    OUT.mkdir(parents=True, exist_ok=True)
    with SHEET.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for n, (split, c, it) in enumerate(picked, 1):
            s, e = it["start"], it["start"] + len(it["raw_span"])
            w.writerow(dict(n=n, split=split, case_id=c["case_id"], item_id=it["item_id"],
                            context=context(c["noisy_transcript"], s, e).replace("\n", " ⏎ "),
                            raw_span=it["raw_span"], label_type=it["label_type"], gold=it["gold"],
                            accept=" | ".join(it["accept"]), reviewer_verdict="", reviewer_label_type="",
                            reviewer_accept="", reviewer_notes=""))
    print(f"wrote {SHEET} ({N} items from {len(pool)}); label types:",
          dict(Counter(it["label_type"] for _, _, it in picked)))


def score() -> None:
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8")))
    done = [r for r in rows if r["reviewer_verdict"].strip()]
    if len(done) < len(rows):
        print(f"warning: {len(rows) - len(done)} of {len(rows)} items not yet reviewed")
    v = Counter(r["reviewer_verdict"].strip().lower() for r in done)
    k, n = v["disagree"], len(done)
    lo, hi = clopper_pearson(k, n)
    res = dict(reviewed=n, verdicts=dict(v), label_error_rate=k / n if n else None, exact95=[lo, hi],
               unsure_counted_as_agree=v["unsure"],
               by_label_type={lt: dict(Counter(r["reviewer_verdict"].strip().lower() for r in done if r["label_type"] == lt))
                              for lt in sorted({r["label_type"] for r in done})},
               disagreements=[{c: r[c] for c in ("case_id", "item_id", "raw_span", "label_type", "gold", "accept",
                                                  "reviewer_label_type", "reviewer_accept", "reviewer_notes")}
                              for r in done if r["reviewer_verdict"].strip().lower() == "disagree"])
    (OUT / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("reviewed", "verdicts", "label_error_rate", "exact95")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "score"])
    sample() if ap.parse_args().step == "sample" else score()
