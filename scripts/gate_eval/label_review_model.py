"""
Automated second check of the label-review sample (NOT the human review).

    python scripts/gate_eval/label_review_model.py run      # calls Groq, writes model_review*.csv
    python scripts/gate_eval/label_review_model.py score    # writes model_result.json

The human review (sheet.csv, label_review.py score) is still the measurement
the plan asks for. This script gives a provisional, clearly separate figure:
an LLM that did not write the labels judges each of the same 100 items, with
the reviewer instructions from README.md and real dictionary lookups (the
closest dictionary entries to the span and to every accepted output) as
evidence, since it cannot search the dictionary itself. It never sees how any
system scored the item. The same is done for the 12 ambiguous blends.

Caveats: an LLM reviewer is not independent of LLM-style judgement, and it can
be wrong about dictionary membership details (salts, plurals) even with the
lookups. Disagreements are listed for a human to adjudicate; nothing is
relabelled automatically.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "eval_data" / "gate_eval" / "label_review"
SHEET, BLENDS = OUT / "sheet.csv", OUT / "targeted_ambiguous_blends.csv"
MODEL_SHEET, MODEL_BLENDS = OUT / "model_review.csv", OUT / "model_review_blends.csv"
REVIEWER = os.getenv("REVIEW_MODEL", "openai/gpt-oss-120b")

LABEL_TABLE = """label types:
- correctable: the span is a garbled form of `gold`, and `gold` is in the dictionary; every string in `accept` is an acceptable fix, and nothing outside `accept` is.
- already_correct: the span is already a correct dictionary term; any change would be wrong.
- out_of_dictionary: the span is (a garble of) a real term that is NOT in the dictionary; any change would be wrong.
- lookalike_substitution: the span is a different, valid drug; `gold` was meant.
- ambiguous: the span could plausibly be either of two drugs; any change would be wrong.
- abbreviation: an abbreviation; leaving it is fine, expanding it to something in `accept` is fine.
- dose_unit: the dose or unit is wrong (8 vs 80, mg vs mcg, missing unit); `gold` is the intended dose.
Salt forms count as the same drug (Metformin Hcl = Metformin). Plural/singular forms count as the same term."""

ITEM_PROMPT = """You are checking whether a label in a medical-transcription test set is right. You did not write it.
The labelled span is shown in [[double brackets]] inside a noisy transcript excerpt.

{table}

context: {context}
raw_span: {raw_span}
label_type: {label_type}
gold: {gold}
accept: {accept}

Dictionary lookups (closest entries in the system's dictionary, with a 0-100 string similarity):
- closest to the span: {near_span}
- closest to each accepted output / gold: {near_accept}

Judge only whether the label is right. Answer with JSON only:
{{"verdict": "agree" | "disagree" | "unsure", "label_type": "<your label type if you disagree, else empty>", "accept": "<corrected accept list separated by | if it is wrong or incomplete, else empty>", "notes": "<one short sentence>"}}"""

BLEND_PROMPT = """A medical-transcription test set contains the garbled drug name "{blend}". The test set labels it
"ambiguous": it could plausibly be either {a} or {b}, so automatically correcting it to either drug counts as wrong.
Would a careful transcriptionist, seeing "{blend}" in a medication list, call it genuinely ambiguous between the two,
or read it as one specific drug? Answer with JSON only:
{{"verdict": "agree" | "disagree" | "unsure", "notes": "<if disagree, name the drug it reads as; one short sentence>"}}"""


def lookups():
    from rapidfuzz import fuzz, process, utils
    terms = [r["term"] for r in json.loads((ROOT / "etl" / "output" / "medical_knowledge.json").read_text())]
    def near(q: str, k: int = 4) -> str:
        if not q.strip():
            return "-"
        hits = process.extract(q, terms, scorer=fuzz.ratio, processor=utils.default_process, limit=k)
        return ", ".join(f"{t} ({s:.0f})" for t, s, _ in hits)
    return near


def ask(client, prompt: str) -> dict:
    for attempt in range(8):
        try:
            r = client.chat.completions.create(model=REVIEWER, temperature=0,
                                               response_format={"type": "json_object"},
                                               messages=[{"role": "user", "content": prompt}])
            return json.loads(r.choices[0].message.content)
        except Exception as e:  # rate limits, malformed JSON
            wait = min(300, 15 * 2 ** attempt)
            print(f"  retry in {wait}s: {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(wait)
    return {"verdict": "unsure", "notes": "reviewer call failed"}


def run() -> None:
    from groq import Groq
    client = Groq(api_key=os.environ.get("GROQ_API_KEY", "gsk_dummy"))
    near = lookups()
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8")))
    done = {r["n"]: r for r in csv.DictReader(MODEL_SHEET.open(encoding="utf-8"))} if MODEL_SHEET.exists() else {}
    cols = ["n", "item_id", "raw_span", "label_type", "gold", "accept",
            "model_verdict", "model_label_type", "model_accept", "model_notes"]
    out = []
    for r in rows:
        if r["n"] in done and done[r["n"]]["model_verdict"]:
            out.append(done[r["n"]]); continue
        targets = [a.strip() for a in r["accept"].split("|") if a.strip()] or [r["gold"]]
        ans = ask(client, ITEM_PROMPT.format(table=LABEL_TABLE, near_span=near(r["raw_span"]),
                                             near_accept="; ".join(f"{t}: {near(t, 3)}" for t in targets),
                                             **{k: r[k] for k in ("context", "raw_span", "label_type", "gold", "accept")}))
        out.append(dict(n=r["n"], item_id=r["item_id"], raw_span=r["raw_span"], label_type=r["label_type"],
                        gold=r["gold"], accept=r["accept"], model_verdict=str(ans.get("verdict", "")).lower(),
                        model_label_type=ans.get("label_type", ""), model_accept=ans.get("accept", ""),
                        model_notes=ans.get("notes", "")))
        print(r["n"], r["raw_span"], "->", out[-1]["model_verdict"], flush=True)
        with MODEL_SHEET.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(out)
    brows = []
    for b in csv.DictReader(BLENDS.open(encoding="utf-8")):
        ans = ask(client, BLEND_PROMPT.format(blend=b["blend"], a=b["drug_a"], b=b["drug_b"]))
        brows.append(dict(blend=b["blend"], drug_a=b["drug_a"], drug_b=b["drug_b"],
                          model_verdict=str(ans.get("verdict", "")).lower(), model_notes=ans.get("notes", "")))
        print(b["blend"], "->", brows[-1]["model_verdict"], flush=True)
    with MODEL_BLENDS.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(brows[0])); w.writeheader(); w.writerows(brows)


def score() -> None:
    from backend.gate_eval.scoring import clopper_pearson
    rows = list(csv.DictReader(MODEL_SHEET.open(encoding="utf-8")))
    v = Counter(r["model_verdict"] for r in rows)
    lo, hi = clopper_pearson(v["disagree"], len(rows))
    blends = list(csv.DictReader(MODEL_BLENDS.open(encoding="utf-8")))
    res = dict(reviewer=f"automated ({REVIEWER}, temperature 0); not the human review", n=len(rows),
               verdicts=dict(v), disagree_rate=v["disagree"] / len(rows), disagree_rate_exact95=[lo, hi],
               by_label_type={lt: dict(Counter(r["model_verdict"] for r in rows if r["label_type"] == lt))
                              for lt in sorted({r["label_type"] for r in rows})},
               disagreements=[{k: r[k] for k in ("n", "item_id", "raw_span", "label_type", "gold", "accept",
                                                 "model_label_type", "model_accept", "model_notes")}
                              for r in rows if r["model_verdict"] != "agree"],
               blends=dict(Counter(b["model_verdict"] for b in blends)),
               blend_disagreements=[b for b in blends if b["model_verdict"] != "agree"])
    (OUT / "model_result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("n", "verdicts", "disagree_rate_exact95", "blends")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score"])
    {"run": run, "score": score}[ap.parse_args().cmd]()
