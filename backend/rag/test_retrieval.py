"""
End-to-end retrieval smoke tests.

Run:
    python -m backend.rag.test_retrieval
"""

import logging
import sys

from backend.rag.retrieve import (
    MedicalMatch,
    retrieve_diseases,
    retrieve_medical_terms,
    retrieve_medications,
    retrieve_treatments,
)

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# (query, optional_category, description)
TEST_CASES: list[tuple[str, str | None, str]] = [
    ("patient taking metaformin",          None,          "Typo tolerance → Metformin"),
    ("high blood pressure medication",     "Medication",  "Semantic: antihypertensives"),
    ("bleeding disorder in children",      "Disease",     "Semantic: Hemophilia"),
    ("type 2 diabetes insulin resistance", None,          "Diabetes treatment cluster"),
    ("chest pain shortness of breath",     "Disease",     "Cardiac symptom cluster"),
    ("antibiotic for bacterial infection", "Medication",  "Antibiotic class"),
    ("surgery to remove tumor",            "Treatment",   "Oncology procedure"),
]


def _print_results(query: str, category: str | None, results: list[MedicalMatch]) -> None:
    label = f"  category={category}" if category else ""
    print(f"\n{'='*62}")
    print(f"  Query : '{query}'{label}")
    print(f"{'='*62}")
    if not results:
        print("  (no results)")
        return
    for i, r in enumerate(results, 1):
        bar = "█" * int(r["similarity"] * 20)
        print(
            f"  {i}. [{r['category']:10}] {r['term']:<35} "
            f"sim={r['similarity']:.4f} {bar}"
        )


def main() -> int:
    failures = 0
    for query, category, description in TEST_CASES:
        log.info("Test: %s", description)
        try:
            if category:
                results = retrieve_medical_terms(query, top_k=5, category=category)
            else:
                results = retrieve_medical_terms(query, top_k=5)
            _print_results(query, category, results)
        except Exception as exc:
            log.error("FAILED — %s: %s", description, exc)
            failures += 1

    print(f"\n{'='*62}")
    print(f"  {len(TEST_CASES) - failures}/{len(TEST_CASES)} tests passed.")
    print(f"{'='*62}\n")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
