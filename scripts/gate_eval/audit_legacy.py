"""
Audit of the legacy evaluation artifacts against the committed dictionary.

Every number in docs/AUDIT.md comes from this script. No network, no database,
no model calls: it reads committed JSON only.

    python scripts/gate_eval/audit_legacy.py            # human-readable report
    python scripts/gate_eval/audit_legacy.py --json     # machine-readable

Writes eval_data/gate_eval/audit_legacy.json.
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.gate_eval.lexicon import Lexicon, load_records, norm  # noqa: E402

EVAL = ROOT / "eval_data"
OUT = EVAL / "gate_eval" / "audit_legacy.json"

# Aliases that the archived patch scripts inserted straight into the live
# Postgres database, never into the committed dictionary JSON (see the
# docstrings in archive/patches_applied/). Listed here only so the audit can
# say how much of the legacy result depended on state that is not in git.
DB_ONLY_PATCHES = [
    {"alias": "Sitagliptin", "target": "MED00824", "source": "patch_brand_aliases_and_combos.py"},
    {"alias": "Prozac", "target": "generic 'fluoxetine' (not in dictionary)", "source": "patch_brand_aliases_and_combos.py"},
    {"alias": "Inderal", "target": "generic 'propranolol'", "source": "patch_brand_aliases_and_combos.py"},
    {"alias": "Zyrtec", "target": "generic 'cetirizine'", "source": "patch_brand_aliases_and_combos.py"},
    {"alias": "NSAIDs", "target": "MED01096", "source": "patch_nsaid_medication_category.py"},
    {"alias": "NSA IDS", "target": "MED01096", "source": "patch_nsaid_medication_category.py"},
]


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def word_edits(raw: str, corrected: str) -> list[tuple[str, str]]:
    a, b = raw.split(), corrected.split()
    edits = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        src = " ".join(a[i1:i2]).strip(".,;:!? ")
        dst = " ".join(b[j1:j2]).strip(".,;:!? ")
        # "omeprizol, omeprizol," -> one edit per distinct word pair
        src_parts = [s.strip(".,;:!? ") for s in src.split(",")]
        dst_parts = [s.strip(".,;:!? ") for s in dst.split(",")]
        if len(src_parts) == len(dst_parts) > 1 and len(set(src_parts)) == 1:
            src, dst = src_parts[0], dst_parts[0]
        edits.append((src, dst))
    return edits


def audit() -> dict:
    lex = Lexicon(load_records())
    records = lex.records
    report: dict = {}

    # ── Dictionary integrity ─────────────────────────────────────────────
    meds_json = load(ROOT / "etl" / "output" / "medications.json")
    cats = Counter(r["category"] for r in records)
    by_lower: dict[str, set] = {}
    for r in records:
        by_lower.setdefault(r["term"].lower(), set()).add(r["id"])
    dup_terms = {k: v for k, v in by_lower.items() if len(v) > 1}
    ingredient_aliases = [s for s in lex.surfaces if s.kind == "ingredient"]
    report["dictionary"] = {
        "records": len(records),
        "by_category": dict(cats),
        "medications_json_records": len(meds_json),
        "medication_records_in_merged_file": cats["Medication"],
        "merge_py_would_drop": cats["Medication"] - len(meds_json),
        "terms_shared_by_multiple_ids": len(dup_terms),
        "ingredient_aliases_pointing_at_combination_products": len(ingredient_aliases),
        "db_only_patches_not_in_git": DB_ONLY_PATCHES,
    }

    # ── seed_dataset.json (the hand-labeled correction eval set) ────────
    seed = load(EVAL / "seed_dataset.json")
    seed_rows = []
    for c in seed["cases"]:
        for t in c["expected_terms"]:
            cid = t["expected_canonical_id"]
            dict_term = lex.term(cid) if cid else None
            problems = []
            if t["raw_span"] not in c["whisper_transcript"]:
                problems.append("raw_span not a substring of whisper_transcript")
            if cid and dict_term is None:
                problems.append(f"id {cid} not in dictionary")
            if cid and dict_term and dict_term.lower() != t["expected_canonical_term"].lower():
                problems.append(f"label term {t['expected_canonical_term']!r} != dictionary term {dict_term!r} for {cid}")
            if cid is None and lex.exact(t["expected_canonical_term"]):
                problems.append("labeled coverage gap but term exists in dictionary")
            if dict_term and " and " in dict_term.lower() and t["error_type"] == "combo_ingredient":
                problems.append(f"label treats inserting combination product {dict_term!r} as correct for a single-ingredient mention")
            seed_rows.append({"case_id": c["case_id"], "raw_span": t["raw_span"],
                              "label": t["expected_canonical_term"], "id": cid,
                              "dictionary_term": dict_term, "problems": problems})
    report["seed_dataset"] = {
        "cases": len(seed["cases"]),
        "labeled_terms": len(seed_rows),
        "terms_with_problems": sum(1 for r in seed_rows if r["problems"]),
        "rows": seed_rows,
    }

    # ── draft_eval_cases.json (system-suggested labels awaiting review) ──
    drafts = load(EVAL / "draft_eval_cases.json")
    draft_rows = []
    for d in drafts:
        for t in d["suggested_expected_terms"]:
            draft_rows.append({"case_id": d["case_id"], "raw_span": t["raw_span"],
                               "suggested": t["expected_canonical_term"],
                               "should_correct": t["should_correct"], "status": d["status"]})
    report["draft_eval_cases"] = {"cases": len(drafts), "status": dict(Counter(d["status"] for d in drafts)),
                                  "rows": draft_rows}

    # ── Synthetic corpus labels vs dictionary ───────────────────────────
    corpus = load(EVAL / "synthetic_clinical_corpus.json")
    all_cases = corpus["cases"] + corpus["asr_stress_cases"]
    names = Counter()
    for c in all_cases:
        for m in c["expected_medications"]:
            names[("medication", m["name"])] += 1
        for a in c["expected_allergies"]:
            names[("allergy", a["allergen"])] += 1
        for cond in c["expected_conditions"]:
            names[("condition", cond)] += 1
    missing = sorted({(k, n) for (k, n) in names if not lex.exact(n)})
    not_spoken = []
    for c in all_cases:
        for m in c["expected_medications"]:
            if m["name"].lower() not in c["transcript"].lower():
                not_spoken.append({"case_id": c["case_id"], "label": m["name"]})
    report["synthetic_corpus"] = {
        "cases": len(all_cases),
        "distinct_labeled_names": len(names),
        "labeled_names_not_in_dictionary_or_generated_aliases": [{"kind": k, "name": n} for k, n in missing],
        "medication_labels_not_present_in_the_tts_script": not_spoken,
    }

    # ── Legacy 25-case benchmark (corpus_pipeline_results.json) ─────────
    results = load(EVAL / "corpus_pipeline_results.json")
    corpus_by_id = {c["case_id"]: c for c in all_cases}
    valid = [r for r in results if "item_results" in r]
    items = [(r, it) for r in valid for it in r["item_results"]]
    success = [(r, it) for r, it in items if it["outcome"].endswith("_soap_ok")]
    success_without_name_in_corrected_text = [
        {"case_id": r["case_id"], "name": it["name"], "outcome": it["outcome"]}
        for r, it in success
        if it["name"].lower() not in r["corrected_transcript"].lower()
    ]
    failures = [(r, it) for r, it in items if it["outcome"] == "correction_failed"]
    failure_rows = []
    for r, it in failures:
        script = corpus_by_id[r["case_id"]]["transcript"]
        reasons = []
        if it["name"].lower() not in script.lower():
            reasons.append("label names a drug that is not in the TTS script (not recoverable from speech)")
        if not lex.exact(it["name"]):
            reasons.append("label term not in committed dictionary (or its generated aliases)")
        failure_rows.append({"case_id": r["case_id"], "name": it["name"], "reasons": reasons})

    judgments = load(EVAL / "gate_eval" / "legacy_edit_judgments.json")
    jkey = {(e["case_id"], norm(e["raw"]), norm(e["replacement"])): e for e in judgments["edits"]}
    edits, unjudged = [], []
    for r in valid:
        seen = set()
        for src, dst in word_edits(r["raw_transcript"], r["corrected_transcript"]):
            key = (r["case_id"], norm(src), norm(dst))
            if key in seen:
                continue
            seen.add(key)
            j = jkey.get(key)
            if j is None:
                unjudged.append(key)
                continue
            edits.append(j)
    judged = Counter(e["judgment"] for e in edits)
    combo = [e for e in edits if " and " in e["replacement"].lower() or "metformin hcl" in e["replacement"].lower()]

    report["legacy_benchmark"] = {
        "cases_in_results_file": len(results),
        "cases_errored_and_excluded": [r["case_id"] for r in results if "item_results" not in r],
        "items_scored": len(items),
        "items_counted_successful": len(success),
        "reported_success_rate": len(success) / len(items) if items else 0.0,
        "successful_items_whose_name_is_absent_from_corrected_transcript": success_without_name_in_corrected_text,
        "correction_failed_items": len(failures),
        "correction_failed_breakdown": failure_rows,
        "distinct_transcript_edits": len(edits),
        "edits_without_judgment": [list(k) for k in unjudged],
        "edit_judgments": dict(judged),
        "edits_inserting_a_combination_product": len(combo),
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    rep = audit()
    OUT.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return
    d, s, lb, sc = rep["dictionary"], rep["seed_dataset"], rep["legacy_benchmark"], rep["synthetic_corpus"]
    print("DICTIONARY")
    for k, v in d.items():
        if k != "db_only_patches_not_in_git":
            print(f"  {k}: {v}")
    print(f"  db-only patches (not in git): {len(d['db_only_patches_not_in_git'])}")
    print(f"\nSEED DATASET: {s['labeled_terms']} labeled terms in {s['cases']} cases, {s['terms_with_problems']} with problems")
    for r in s["rows"]:
        for p in r["problems"]:
            print(f"  [{r['case_id']}] {r['raw_span']!r}: {p}")
    print(f"\nDRAFT CASES: {rep['draft_eval_cases']['cases']} ({rep['draft_eval_cases']['status']})")
    print(f"\nSYNTHETIC CORPUS: {sc['cases']} cases, {sc['distinct_labeled_names']} distinct labeled names")
    print(f"  not in dictionary/aliases: {len(sc['labeled_names_not_in_dictionary_or_generated_aliases'])}")
    for m in sc["labeled_names_not_in_dictionary_or_generated_aliases"]:
        print(f"    {m['kind']}: {m['name']}")
    print(f"  medication labels not in the TTS script: {len(sc['medication_labels_not_present_in_the_tts_script'])}")
    for m in sc["medication_labels_not_present_in_the_tts_script"]:
        print(f"    {m['case_id']}: {m['label']}")
    print("\nLEGACY BENCHMARK")
    for k, v in lb.items():
        if isinstance(v, list):
            print(f"  {k}: {len(v)}")
            for x in v:
                print(f"    {x}")
        else:
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
