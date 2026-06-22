"""
Root-cause analysis of the 25-case benchmark, reusing EXISTING fault-tree
logic from backend/evaluation/runner.py — no new pipeline infrastructure,
no new synthetic data. Pure analysis over already-collected results.

Task 1: every unrecovered ASR failure ("correction_failed") run through the
        existing _diagnose_failure() fault tree for precise stage attribution.
Task 2: every SOAP fact-dropping case traced (corrected transcript vs
        ClinicalStructure vs SOAP note) to find exactly where the fact was lost.
Task 4: allergen failures analyzed separately from medication failures.
"""

import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from dotenv import load_dotenv
load_dotenv()

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

logging.basicConfig(level=logging.ERROR)

from backend.correction.models import CandidateAudit
from backend.evaluation.models import ExpectedTerm
from backend.evaluation.runner import _canonical_id_exists, _diagnose_failure
from backend.extraction.audit_log import DEFAULT_DB_PATH as CORRECTION_DB, fetch_all as fetch_correction_rows
from backend.rag.retrieve import retrieve_medical_terms, term_exists_exact

RESULTS_PATH = Path("eval_data/corpus_pipeline_results.json")
SEP = "=" * 80


# ── Shared lookups ───────────────────────────────────────────────────────────

def lookup_canonical_id(name: str) -> str | None:
    """Exact match first; a very-high-confidence semantic match also counts
    as 'exists, just under different phrasing' rather than a coverage gap."""
    exact = term_exists_exact(name)
    if exact:
        return exact["id"]
    candidates = retrieve_medical_terms(name, top_k=1)
    if candidates and candidates[0]["similarity"] >= 0.90:
        return candidates[0]["id"]
    return None


def fuzzy_match(a: str, b: str) -> bool:
    """Bidirectional substring match — catches legitimate canonicalization
    (e.g. 'Seasonal Allergic Rhinitis' ground truth vs canonicalized
    'Allergic Rhinitis' in structure) that one-directional containment
    misclassifies as a regression."""
    a, b = a.strip().lower(), b.strip().lower()
    return bool(a) and bool(b) and (a in b or b in a)


def find_matching_audit_row(case_rows: list, expected_name: str):
    name_lower = expected_name.lower()
    for r in case_rows:
        if name_lower in (r["raw_term"] or "").lower() or (r["normalized_term"] and name_lower in r["normalized_term"].lower()):
            return r
    for r in case_rows:
        if r["raw_term"] and r["raw_term"].lower() in name_lower:
            return r
    return None


# ── Task 1: fault-tree attribution for unrecovered ASR failures ────────────

def task1_fault_tree_attribution(results: list) -> list:
    all_rows = fetch_correction_rows(CORRECTION_DB)
    unrecovered = [
        (r["case_id"], r["category"], item)
        for r in results if "item_results" in r
        for item in r["item_results"]
        if item["outcome"] == "correction_failed"
    ]

    print(f"\n{SEP}\nTASK 1 — FAULT-TREE ATTRIBUTION FOR UNRECOVERED ASR FAILURES\n{SEP}")
    print(f"Total unrecovered items: {len(unrecovered)}\n")

    findings = []
    for case_id, category, item in unrecovered:
        name = item["name"]
        section = item["section"]
        case_rows = [r for r in all_rows if r["transcript_id"] == case_id]

        canonical_id = lookup_canonical_id(name)
        audit_row = find_matching_audit_row(case_rows, name)

        expected = ExpectedTerm(
            raw_span=name, expected_normalized=name.lower(),
            expected_canonical_term=name, expected_canonical_id=canonical_id,
            category=section, should_correct=True, error_type="unknown",
        )
        audit = None
        if audit_row is not None:
            audit = CandidateAudit(
                raw_term=audit_row["raw_term"], action=audit_row["action"],
                similarity=audit_row["score"] or 0.0,
                normalized_term=audit_row["normalized_term"],
                matched_term=audit_row["retrieved_candidate"],
                matched_via=audit_row["matched_via"],
            )

        failure_category = _diagnose_failure(expected, audit)

        finding = {
            "case_id": case_id, "category": category, "section": section, "name": name,
            "canonical_id_found": canonical_id, "matched_audit_row": audit_row["raw_term"] if audit_row else None,
            "fault_tree_category": failure_category,
        }
        findings.append(finding)
        print(f"  [{section:11}] {name!r:30} case={case_id:35} -> {failure_category}")
        if audit_row:
            print(f"      (matched audit row: raw_term={audit_row['raw_term']!r}, "
                  f"normalized={audit_row['normalized_term']!r}, action={audit_row['action']})")
        else:
            print(f"      (no matching audit row found — never extracted at all)")

    print(f"\n--- Fault-tree category counts ---")
    counts = Counter(f["fault_tree_category"] for f in findings)
    for cat, n in counts.most_common():
        print(f"  {cat:25} {n}")

    return findings


# ── Task 2: SOAP fact-dropping investigation ────────────────────────────────

def task2_soap_fact_dropping(results: list) -> list:
    print(f"\n{SEP}\nTASK 2 — SOAP FACT-DROPPING INVESTIGATION\n{SEP}")

    dropped = [
        (r, item) for r in results if "item_results" in r
        for item in r["item_results"]
        if item["outcome"].endswith("_generation_failed")
    ]
    print(f"Total fact-dropping instances: {len(dropped)}\n")

    findings = []
    for r, item in dropped:
        name = item["name"]
        section = item["section"]
        structure = r.get("structured_output", {})
        note = r.get("soap_note", {})
        soap_text = " ".join([note.get("subjective", ""), note.get("objective", ""),
                               note.get("assessment", ""), note.get("plan", "")])

        section_items = structure.get(section, [])
        section_names = [
            i.get("name") or i.get("allergen") or i.get("text", "") for i in section_items
        ]
        in_structure = any(fuzzy_match(name, sn) for sn in section_names)
        in_corrected = (name.lower() in r.get("corrected_transcript", "").lower()) or in_structure
        canonical_forms = [sn for sn in section_names if fuzzy_match(name, sn)] + [name]
        in_soap = any((form or "").lower() in soap_text.lower() for form in canonical_forms)

        print(f"  [{r['case_id']}] [{section}] {name!r}")
        print(f"    in corrected_transcript : {in_corrected}")
        print(f"    in ClinicalStructure    : {in_structure}  (structure.{section} = {section_names})")
        print(f"    in SOAP note text       : {in_soap}")
        print(f"    SOAP note: S={note.get('subjective','')[:100]!r}")
        print(f"               O={note.get('objective','')[:100]!r}")
        print(f"               A={note.get('assessment','')[:100]!r}")
        print(f"               P={note.get('plan','')[:100]!r}")
        print()

        findings.append({
            "case_id": r["case_id"], "section": section, "name": name,
            "in_corrected_transcript": in_corrected, "in_structure": in_structure, "in_soap": in_soap,
            "lost_at_stage": "structuring" if not in_structure else "generation",
        })

    print("--- Summary: where facts were lost ---")
    stage_counts = Counter(f["lost_at_stage"] for f in findings)
    for stage, n in stage_counts.items():
        print(f"  Lost at {stage:12}: {n}")

    return findings


# ── Task 4: allergen vs medication failure analysis ─────────────────────────

def task4_allergen_vs_medication(fault_tree_findings: list) -> None:
    print(f"\n{SEP}\nTASK 4 — ALLERGEN vs MEDICATION FAILURE ANALYSIS\n{SEP}")

    allergens = [f for f in fault_tree_findings if f["section"] == "allergies"]
    medications = [f for f in fault_tree_findings if f["section"] == "medications"]

    print(f"\nAllergen failures (n={len(allergens)}):")
    allergen_cats = Counter(f["fault_tree_category"] for f in allergens)
    for cat, n in allergen_cats.most_common():
        print(f"  {cat:25} {n}")
    print("  Items:")
    for f in allergens:
        print(f"    {f['name']!r:40} canonical_id_found={f['canonical_id_found']}  -> {f['fault_tree_category']}")

    print(f"\nMedication failures (n={len(medications)}):")
    med_cats = Counter(f["fault_tree_category"] for f in medications)
    for cat, n in med_cats.most_common():
        print(f"  {cat:25} {n}")
    print("  Items:")
    for f in medications:
        print(f"    {f['name']!r:40} canonical_id_found={f['canonical_id_found']}  -> {f['fault_tree_category']}")

    print(f"\n--- Interpretation ---")
    allergen_coverage_gaps = sum(1 for f in allergens if f["fault_tree_category"] == "dictionary_coverage")
    med_coverage_gaps = sum(1 for f in medications if f["fault_tree_category"] == "dictionary_coverage")
    print(f"  Allergen failures that are dictionary_coverage gaps: {allergen_coverage_gaps}/{len(allergens) or 1} "
          f"({allergen_coverage_gaps/(len(allergens) or 1):.0%})")
    print(f"  Medication failures that are dictionary_coverage gaps: {med_coverage_gaps}/{len(medications) or 1} "
          f"({med_coverage_gaps/(len(medications) or 1):.0%})")


def main() -> None:
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    fault_tree_findings = task1_fault_tree_attribution(results)
    soap_findings = task2_soap_fact_dropping(results)
    task4_allergen_vs_medication(fault_tree_findings)

    out_path = Path("eval_data/root_cause_analysis_results.json")
    out_path.write_text(json.dumps({
        "fault_tree_findings": fault_tree_findings,
        "soap_fact_dropping_findings": soap_findings,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{SEP}\nFull results saved to {out_path}\n{SEP}")


if __name__ == "__main__":
    main()
