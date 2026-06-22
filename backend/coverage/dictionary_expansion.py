"""
Task B — Candidate dictionary expansion report.

Buckets frequently-unmatched terms into HIGH/MEDIUM/LOW priority for manual
(or batch-curated) addition to the dictionary, based on observed occurrence
count in the audit log.
"""

from backend.coverage.analysis import get_unmatched_terms
from backend.coverage.models import DictionaryAdditionCandidate

# Occurrence-count cutoffs. These are placeholders calibrated for a mature
# dataset, not the current 7-row smoke-test data — see MIN_SAMPLE_SIZE_FOR_CONFIDENCE.
HIGH_PRIORITY_MIN_COUNT = 5
MEDIUM_PRIORITY_MIN_COUNT = 2


def classify_priority(occurrence_count: int) -> str:
    if occurrence_count >= HIGH_PRIORITY_MIN_COUNT:
        return "HIGH"
    if occurrence_count >= MEDIUM_PRIORITY_MIN_COUNT:
        return "MEDIUM"
    return "LOW"


def build_expansion_report(rows: list) -> dict[str, list[DictionaryAdditionCandidate]]:
    stats = get_unmatched_terms(rows, min_count=1)

    buckets: dict[str, list[DictionaryAdditionCandidate]] = {
        "HIGH_PRIORITY_ADDITIONS": [],
        "MEDIUM_PRIORITY_ADDITIONS": [],
        "LOW_PRIORITY_ADDITIONS": [],
    }

    for s in stats:
        priority = classify_priority(s.occurrence_count)
        candidate = DictionaryAdditionCandidate(
            extracted_term=s.sample_raw_terms[0] if s.sample_raw_terms else s.normalized_term,
            normalized_term=s.normalized_term,
            top_candidates=[
                {"term": s.best_candidate_seen, "similarity": s.best_similarity_seen}
            ] if s.best_candidate_seen else [],
            occurrence_count=s.occurrence_count,
            priority=priority,
        )
        buckets[f"{priority}_PRIORITY_ADDITIONS"].append(candidate)

    return buckets
