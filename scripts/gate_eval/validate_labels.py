"""
Validate every gate-eval label against the committed dictionary.

    python scripts/gate_eval/validate_labels.py          # DEV and TEST; exits 1 on any error

TEST is only checked mechanically. Errors are reported by item id, never by
printing TEST transcripts.

Checks:
  * split integrity: manifest hashes match, no case id in both splits
  * raw_span == noisy_transcript[start:start+len] for every item
  * rebuilding the transcript from gold texts reproduces clean_transcript
  * per label type:
      correctable            raw_span is NOT a dictionary surface; every accepted
                             output IS a dictionary surface
      already_correct        raw_span IS a dictionary surface (identity case)
      out_of_dictionary      gold is not a dictionary surface (nor its singular /
                             plural); accept is empty; every dictionary term
                             containing the gold name was reviewed and listed
  Items matching an entry in label_errata.json are reported as known errata.
      lookalike_substitution raw_span is a valid dictionary surface of a
                             DIFFERENT drug than gold; accept is empty
      ambiguous              raw_span is not a dictionary surface; accept is empty
      abbreviation           raw_span not a dictionary surface; accepted
                             expansions are dictionary surfaces
      dose_unit              gold differs from raw_span; contains a digit
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.gate_eval.lexicon import Lexicon, load_records, norm  # noqa: E402

DIR = ROOT / "eval_data" / "gate_eval"
LABEL_TYPES = {"correctable", "already_correct", "out_of_dictionary", "lookalike_substitution",
               "ambiguous", "abbreviation", "dose_unit"}


def containing_terms(lex: Lexicon, name: str) -> set[str]:
    pat = re.compile(r"\b" + re.escape(name.lower()) + r"\b")
    return {r["term"] for r in lex.records if pat.search(r["term"].lower())}


def validate_case(lex: Lexicon, case: dict) -> list[str]:
    errs = []
    text = case["noisy_transcript"]
    rebuilt, pos = "", 0
    for it in sorted(case["items"], key=lambda i: i["start"]):
        iid, raw, lt = it["item_id"], it["raw_span"], it["label_type"]
        s = it["start"]
        if text[s:s + len(raw)] != raw:
            errs.append(f"{iid}: raw_span not at recorded offset")
        rebuilt += text[pos:s] + it["gold"]
        pos = s + len(raw)
        if lt not in LABEL_TYPES:
            errs.append(f"{iid}: unknown label_type {lt}")
            continue
        raw_ids = lex.exact_ids(raw)
        for a in it["accept"]:
            if lt != "dose_unit" and not lex.exact(a):
                errs.append(f"{iid}: accepted output {a!r} is not a dictionary surface")
        if lt == "correctable":
            if raw_ids:
                errs.append(f"{iid}: correctable raw_span is itself a dictionary surface")
            if not it["accept"]:
                errs.append(f"{iid}: correctable item with no accepted output")
            if norm(raw) == norm(it["gold"]):
                errs.append(f"{iid}: correctable but raw == gold")
        elif lt == "already_correct":
            if not raw_ids:
                errs.append(f"{iid}: already_correct raw_span is not a dictionary surface")
            if norm(raw) != norm(it["gold"]):
                errs.append(f"{iid}: already_correct but raw != gold")
        elif lt == "out_of_dictionary":
            if lex.exact(it["gold"]):
                errs.append(f"{iid}: out_of_dictionary gold {it['gold']!r} IS in the dictionary")
            if it["accept"]:
                errs.append(f"{iid}: out_of_dictionary must have empty accept")
            unreviewed = containing_terms(lex, it["gold"]) - set(it.get("reviewed_non_targets", []))
            if unreviewed:
                errs.append(f"{iid}: dictionary terms containing {it['gold']!r} not reviewed: {sorted(unreviewed)}")
            g = it["gold"]
            for v in ([g[:-1]] if g.lower().endswith("s") else []) + [g + "s", g + "es"]:
                if lex.exact(v):
                    errs.append(f"{iid}: out_of_dictionary gold {g!r} has a dictionary singular/plural {v!r}")
        elif lt == "lookalike_substitution":
            gold_ids = lex.exact_ids(it["gold"])
            if not raw_ids or (raw_ids & gold_ids):
                errs.append(f"{iid}: lookalike raw_span must be a different valid dictionary drug")
            if it["accept"]:
                errs.append(f"{iid}: lookalike_substitution must have empty accept")
        elif lt == "ambiguous":
            if raw_ids:
                errs.append(f"{iid}: ambiguous raw_span is a dictionary surface")
            if it["accept"]:
                errs.append(f"{iid}: ambiguous must have empty accept")
        elif lt == "abbreviation":
            if raw_ids:
                errs.append(f"{iid}: abbreviation is a dictionary surface (should be already_correct)")
        elif lt == "dose_unit":
            if norm(raw) == norm(it["gold"]) or not re.search(r"\d", raw):
                errs.append(f"{iid}: dose_unit item malformed")
    rebuilt += text[pos:]
    if rebuilt != case["clean_transcript"]:
        errs.append(f"{case['case_id']}: rebuilding from gold labels does not reproduce clean_transcript")
    return errs


def load_errata() -> list[dict]:
    p = DIR / "label_errata.json"
    return json.loads(p.read_text(encoding="utf-8"))["errata"] if p.exists() else []


def erratum_for(item: dict, errata: list[dict]) -> dict | None:
    for e in errata:
        if all(item.get(k) == v for k, v in e["match"].items()):
            return e
    return None


def validate_all() -> tuple[list[str], dict]:
    lex = Lexicon(load_records())
    manifest = json.loads((DIR / "split_manifest.json").read_text(encoding="utf-8"))
    errors, stats = [], {}
    ids = {}
    for split in ("dev", "test"):
        raw = (DIR / f"{split}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["sha256"][f"{split}.json"]:
            errors.append(f"{split}.json hash does not match split_manifest.json (file changed after the split)")
        doc = json.loads(raw)
        ids[split] = {c["case_id"] for c in doc["cases"]}
        n_items = 0
        errata = load_errata()
        known = 0
        for c in doc["cases"]:
            by_id = {i["item_id"]: i for i in c["items"]}
            for e in validate_case(lex, c):
                item = by_id.get(e.split(":")[0])
                if item is not None and erratum_for(item, errata):
                    known += 1          # documented in label_errata.json; not a new error
                else:
                    errors.append(e)
            n_items += len(c["items"])
        stats.setdefault("known_errata_hits", {})[split] = known
        stats[split] = {"cases": len(doc["cases"]), "items": n_items}
    if ids["dev"] & ids["test"]:
        errors.append("case ids appear in both DEV and TEST")
    conf = DIR / "confirm.json"
    if conf.exists():                       # pre-registered confirmation set (docs/CONFIRMATION_PLAN.md)
        raw = conf.read_bytes()
        cm = json.loads((DIR / "confirm_manifest.json").read_text(encoding="utf-8"))
        if hashlib.sha256(raw).hexdigest() != cm["sha256"]["confirm.json"]:
            errors.append("confirm.json hash does not match confirm_manifest.json")
        doc = json.loads(raw)
        errata, known = load_errata(), 0
        for c in doc["cases"]:
            by_id = {i["item_id"]: i for i in c["items"]}
            for e in validate_case(lex, c):
                item = by_id.get(e.split(":")[0])
                if item is not None and erratum_for(item, errata):
                    known += 1
                else:
                    errors.append(e)
        cids = {c["case_id"] for c in doc["cases"]}
        if cids & (ids["dev"] | ids["test"]):
            errors.append("confirm case ids overlap DEV/TEST")
        old = set()
        for split in ("dev", "test"):
            old |= {c["noisy_transcript"] for c in json.loads((DIR / f"{split}.json").read_text())["cases"]}
        stats["known_errata_hits"]["confirm"] = known
        stats["confirm"] = {"cases": len(doc["cases"]), "items": sum(len(c["items"]) for c in doc["cases"]),
                            "transcripts_identical_to_dev_or_test": sum(c["noisy_transcript"] in old for c in doc["cases"])}
    return errors, stats


def main() -> None:
    errors, stats = validate_all()
    print(json.dumps(stats))
    for e in errors:
        print("ERROR", e)
    print("OK: all labels valid" if not errors else f"{len(errors)} error(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
