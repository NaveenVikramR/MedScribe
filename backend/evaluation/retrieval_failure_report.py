"""
Phase 2, Task 3 — Retrieval failure investigation.

For every eval-set term that didn't land a correct top-1 retrieval, produces
a detailed diagnostic: transcript, extracted/normalized term, top-10
candidates with scores, expected ground truth, and a root-cause category
from the existing ordered fault tree (dictionary_coverage / extraction /
normalization / retrieval / threshold).

Run:
    python -m backend.evaluation.retrieval_failure_report
"""

import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.WARNING, format="%(message)s")
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

DATASET_PATH = Path(__file__).parents[2] / "eval_data" / "seed_dataset.json"
SEP = "=" * 72


def main() -> int:
    from backend.evaluation.dataset import load_eval_cases
    from backend.evaluation.runner import run_eval
    from backend.rag.retrieve import retrieve_medical_terms

    cases = load_eval_cases(DATASET_PATH)
    cases_by_id = {c.case_id: c for c in cases}

    report = run_eval(cases, eval_set_version="seed-v1", pipeline_version="retrieval-audit")

    misses = [
        t for t in report.term_outcomes
        if t.should_correct and t.outcome != "correct_auto_correct"
    ]

    print(f"\n{SEP}\nRETRIEVAL FAILURE REPORT\n{SEP}")
    print(f"Total should-correct terms: {sum(1 for t in report.term_outcomes if t.should_correct)}")
    print(f"Misses (not correct_auto_correct): {len(misses)}\n")

    if not misses:
        print("No retrieval failures — every should-correct term auto-corrected cleanly.")
        print(SEP)
        return 0

    for t in misses:
        case = cases_by_id.get(t.case_id)
        expected = next((e for e in case.expected_terms if e.raw_span == t.raw_span), None) if case else None

        print(f"{SEP}")
        print(f"case_id          : {t.case_id}")
        print(f"transcript       : {case.whisper_transcript if case else '?'}")
        print(f"extracted_term   : {t.raw_span!r}")
        print(f"normalized_term  : {expected.expected_normalized if expected else '?'!r}")
        print(f"expected_ground_truth: {t.expected_canonical_term!r}")
        print(f"outcome          : {t.outcome}")
        print(f"root_cause       : {t.failure_category}")
        print(f"actual_action    : {t.actual_action}  (similarity={t.actual_similarity})")

        if expected:
            print(f"\n  Top 10 candidates for normalized_term={expected.expected_normalized!r}:")
            try:
                candidates = retrieve_medical_terms(expected.expected_normalized, top_k=10)
                for i, c in enumerate(candidates, 1):
                    marker = " <-- EXPECTED" if c["id"] == expected.expected_canonical_id else ""
                    print(f"    {i:2}. [{c['category']:10}] {c['term']:<35} "
                          f"sim={c['similarity']:.4f} via={c['matched_via']}{marker}")
                if expected.expected_canonical_id and not any(
                    c["id"] == expected.expected_canonical_id for c in candidates
                ):
                    print(f"    (expected entry {expected.expected_canonical_id!r} not in top 10 at all)")
            except Exception as exc:
                print(f"    ERROR querying retrieval: {exc}")
        print()

    print(f"{SEP}\nROOT CAUSE SUMMARY\n{SEP}")
    from collections import Counter
    counts = Counter(t.failure_category or "none (correctly flagged/handled)" for t in misses)
    for cause, count in counts.most_common():
        print(f"  {cause:35} {count}")
    print(SEP)

    return 0


if __name__ == "__main__":
    sys.exit(main())
