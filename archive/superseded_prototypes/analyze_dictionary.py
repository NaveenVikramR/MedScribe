"""
ARCHIVED — superseded by backend/coverage/. Kept for provenance only; not maintained, and relative paths assume the old repo-root layout.

Static analysis of finaldata/medical_knowledge.json — the source for the
7,000-term medical_terms RAG dictionary.

Investigates:
  1. Salt-form variants (HCl, Besylate, Sodium, Calcium, Sulfate, etc.)
  2. Combination-drug entries (multi-ingredient terms)
  3. Duplicate canonical drugs represented under different surface forms
  4. Opportunities for a normalized lookup form

Read-only — does not touch the database or modify any files.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path(__file__).parent / "finaldata" / "medical_knowledge.json"

SEP = "=" * 72


def load_terms() -> list[dict]:
    with open(DATA_PATH, encoding="utf-8") as f:
        return json.load(f)


# ── 1. Salt-form variants ──────────────────────────────────────────────────

SALT_SUFFIXES = [
    "hcl", "hydrochloride", "besylate", "sodium", "calcium", "potassium",
    "sulfate", "succinate", "tartrate", "maleate", "mesylate", "citrate",
    "phosphate", "acetate", "fumarate", "bitartrate", "dihydrate",
    "monohydrate", "hydrobromide", "napsylate", "pamoate", "tosylate",
    "decanoate", "valerate", "propionate", "benzoate", "gluconate",
    "carbonate", "chloride", "nitrate", "oxalate",
]

_salt_pattern = re.compile(
    r"\b(" + "|".join(re.escape(s) for s in SALT_SUFFIXES) + r")\b",
    re.IGNORECASE,
)


def analyze_salt_forms(terms: list[dict]) -> None:
    print(f"\n{SEP}\n1. SALT-FORM VARIANTS\n{SEP}")

    salted = []
    base_to_variants: dict[str, list[str]] = defaultdict(list)

    for rec in terms:
        term = rec["term"]
        match = _salt_pattern.search(term)
        if match:
            salted.append(rec)
            base = _salt_pattern.sub("", term).strip()
            base = re.sub(r"\s+", " ", base).strip(" -,")
            base_to_variants[base.lower()].append(term)

    print(f"  Total terms                 : {len(terms)}")
    print(f"  Terms with a salt suffix     : {len(salted)} "
          f"({len(salted)/len(terms)*100:.1f}%)")

    # Bases that have 2+ salt-form variants registered separately
    multi_variant_bases = {b: v for b, v in base_to_variants.items() if len(v) > 1}
    print(f"  Base drugs with >=2 salt-form variants in dictionary: "
          f"{len(multi_variant_bases)}")

    print(f"\n  Examples (base drug -> registered salt-form variants):")
    for base, variants in list(multi_variant_bases.items())[:10]:
        print(f"    {base!r:25} -> {variants}")

    print(f"\n  Examples of salt-form terms (raw):")
    for rec in salted[:10]:
        print(f"    [{rec['category']:10}] {rec['term']}")

    # Salt suffix frequency
    suffix_counts = Counter()
    for rec in salted:
        m = _salt_pattern.search(rec["term"])
        if m:
            suffix_counts[m.group(1).lower()] += 1
    print(f"\n  Salt suffix frequency (top 10):")
    for suffix, count in suffix_counts.most_common(10):
        print(f"    {suffix:15} {count}")


# ── 2. Combination-drug entries ────────────────────────────────────────────

_combo_pattern = re.compile(
    r"\b and\b|\b/\b|\+|\bwith\b", re.IGNORECASE
)


def analyze_combinations(terms: list[dict]) -> None:
    print(f"\n{SEP}\n2. COMBINATION-DRUG ENTRIES\n{SEP}")

    combos = [rec for rec in terms if _combo_pattern.search(rec["term"])]
    print(f"  Total terms                 : {len(terms)}")
    print(f"  Combination-style entries    : {len(combos)} "
          f"({len(combos)/len(terms)*100:.1f}%)")

    by_category = Counter(rec["category"] for rec in combos)
    print(f"\n  Breakdown by category:")
    for cat, count in by_category.most_common():
        print(f"    {cat:12} {count}")

    print(f"\n  Examples:")
    for rec in combos[:12]:
        print(f"    [{rec['category']:10}] {rec['term']}")

    # How many combo entries contain a single-ingredient term that ALSO
    # exists standalone in the dictionary (the dilution scenario observed
    # empirically with Hydrochlorothiazide / Atorvastatin)
    all_terms_lower = {rec["term"].lower() for rec in terms}
    diluting = []
    for rec in combos:
        parts = re.split(r"\s+and\s+|/|\+|\s+with\s+", rec["term"], flags=re.IGNORECASE)
        for part in parts:
            part = part.strip()
            if part and part.lower() in all_terms_lower and part.lower() != rec["term"].lower():
                diluting.append((rec["term"], part))

    print(f"\n  Combo entries whose ingredient ALSO exists as a standalone "
          f"entry: {len(diluting)}")
    for combo, ingredient in diluting[:8]:
        print(f"    {combo!r:45} contains standalone {ingredient!r}")


# ── 3. Duplicate canonical drugs under different surface forms ─────────────

def _normalize_for_dup_check(term: str) -> str:
    t = term.lower()
    t = _salt_pattern.sub("", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def analyze_duplicates(terms: list[dict]) -> None:
    print(f"\n{SEP}\n3. DUPLICATE CANONICAL DRUGS UNDER DIFFERENT NAMES\n{SEP}")

    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in terms:
        key = _normalize_for_dup_check(rec["term"])
        if key:
            groups[key].append(rec)

    dupes = {k: v for k, v in groups.items() if len(v) > 1}
    print(f"  Unique normalized keys       : {len(groups)}")
    print(f"  Keys with >1 surface form    : {len(dupes)}")
    total_dupe_records = sum(len(v) for v in dupes.values())
    print(f"  Total records involved       : {total_dupe_records} "
          f"({total_dupe_records/len(terms)*100:.1f}% of dictionary)")

    print(f"\n  Examples (normalized key -> surface forms in DB):")
    shown = 0
    for key, records in dupes.items():
        if shown >= 12:
            break
        surface_forms = [r["term"] for r in records]
        if len(set(s.lower() for s in surface_forms)) > 1:
            print(f"    {key!r:25} -> {surface_forms}")
            shown += 1


# ── 4. Normalized lookup form opportunity ───────────────────────────────────

def analyze_normalization_opportunity(terms: list[dict]) -> None:
    print(f"\n{SEP}\n4. NORMALIZED LOOKUP FORM — PROJECTED IMPACT\n{SEP}")

    normalized_keys = {_normalize_for_dup_check(rec["term"]) for rec in terms}
    print(f"  Raw term count                         : {len(terms)}")
    print(f"  Distinct normalized (salt-stripped) keys: {len(normalized_keys)}")
    reduction = len(terms) - len(normalized_keys)
    print(f"  Collapse potential                      : {reduction} terms "
          f"({reduction/len(terms)*100:.1f}%) could map to a shared "
          f"normalized form")

    print(f"\n  Implication: building a normalized_lookup column (or alias "
          f"table) mapping\n  each raw term to a salt-stripped base form would "
          f"let RAG match on the\n  base form first (recovering the dilution "
          f"loss seen with 'Metformin Hcl' /\n  'Amlodipine Besylate' scoring "
          f"lower than a bare 'Metformin' query would).")


def main() -> None:
    terms = load_terms()
    print(f"\nLoaded {len(terms)} records from {DATA_PATH.name}")

    by_cat = Counter(rec["category"] for rec in terms)
    print(f"Category breakdown: {dict(by_cat)}")

    analyze_salt_forms(terms)
    analyze_combinations(terms)
    analyze_duplicates(terms)
    analyze_normalization_opportunity(terms)
    print(f"\n{SEP}\n")


if __name__ == "__main__":
    main()
