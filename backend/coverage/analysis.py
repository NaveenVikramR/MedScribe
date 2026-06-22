"""
Task A — Coverage analysis: mine the audit log for ignored candidates,
review_required candidates, and low-confidence retrievals, ranked by frequency.

Pure functions over a list of sqlite3.Row — no DB connection management here,
callers pass in rows from backend.extraction.audit_log.fetch_all().
"""

from collections import Counter, defaultdict

from backend.coverage.models import ReviewRequiredStat, UnmatchedTermStat

# "Weak but not hopeless" similarity band — above this, retrieval basically
# worked; below this, there's likely nothing relevant in the dictionary at all.
LOW_CONFIDENCE_FLOOR = 0.50
LOW_CONFIDENCE_CEILING = 0.80


def get_unmatched_terms(rows: list, min_count: int = 1) -> list[UnmatchedTermStat]:
    """Terms whose final action was 'ignored' — extracted but never resolved."""
    ignored = [r for r in rows if r["action"] == "ignored"]
    grouped: dict[str, list] = defaultdict(list)
    for r in ignored:
        key = r["normalized_term"] or r["raw_term"]
        grouped[key].append(r)

    stats = []
    for term, group in grouped.items():
        best = max(group, key=lambda r: r["score"] if r["score"] is not None else -1.0)
        stats.append(
            UnmatchedTermStat(
                normalized_term=term,
                occurrence_count=len(group),
                sample_raw_terms=list(dict.fromkeys(r["raw_term"] for r in group))[:5],
                best_similarity_seen=best["score"] if best["score"] is not None else 0.0,
                best_candidate_seen=best["retrieved_candidate"],
            )
        )

    stats = [s for s in stats if s.occurrence_count >= min_count]
    stats.sort(key=lambda s: s.occurrence_count, reverse=True)
    return stats


def get_review_required_terms(rows: list, min_count: int = 1) -> list[ReviewRequiredStat]:
    """Raw terms that repeatedly landed in review_required (ambiguous margin)."""
    review = [r for r in rows if r["review_required"]]
    grouped: dict[str, list] = defaultdict(list)
    for r in review:
        grouped[r["raw_term"]].append(r)

    stats = []
    for term, group in grouped.items():
        scores = [r["score"] for r in group if r["score"] is not None]
        candidates = Counter(r["retrieved_candidate"] for r in group if r["retrieved_candidate"])
        stats.append(
            ReviewRequiredStat(
                raw_term=term,
                normalized_term=group[0]["normalized_term"],
                occurrence_count=len(group),
                avg_score=sum(scores) / len(scores) if scores else 0.0,
                most_common_candidate=candidates.most_common(1)[0][0] if candidates else None,
            )
        )

    stats = [s for s in stats if s.occurrence_count >= min_count]
    stats.sort(key=lambda s: s.occurrence_count, reverse=True)
    return stats


def get_low_confidence_retrievals(
    rows: list,
    min_count: int = 1,
    floor: float = LOW_CONFIDENCE_FLOOR,
    ceiling: float = LOW_CONFIDENCE_CEILING,
) -> list[UnmatchedTermStat]:
    """
    Normalized terms whose best retrieval landed in the weak band — a real
    candidate was found, but not confidently enough to trust automatically.
    Distinct from get_unmatched_terms: those had similarity too low to even
    be in this band at all.
    """
    weak = [
        r for r in rows
        if r["score"] is not None and floor <= r["score"] < ceiling
    ]
    grouped: dict[str, list] = defaultdict(list)
    for r in weak:
        key = r["normalized_term"] or r["raw_term"]
        grouped[key].append(r)

    stats = []
    for term, group in grouped.items():
        best = max(group, key=lambda r: r["score"])
        stats.append(
            UnmatchedTermStat(
                normalized_term=term,
                occurrence_count=len(group),
                sample_raw_terms=list(dict.fromkeys(r["raw_term"] for r in group))[:5],
                best_similarity_seen=best["score"],
                best_candidate_seen=best["retrieved_candidate"],
            )
        )

    stats = [s for s in stats if s.occurrence_count >= min_count]
    stats.sort(key=lambda s: s.occurrence_count, reverse=True)
    return stats
