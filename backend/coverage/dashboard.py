"""
Task F — Bottleneck dashboard: assembles coverage analysis, dictionary
expansion, alias discovery, and coverage metrics into one ranked report.

Critically: this prints an explicit low-sample-size warning whenever
total_candidates is below MIN_SAMPLE_SIZE_FOR_CONFIDENCE, rather than
silently presenting frequency-ranked findings as if they were reliable.
A bottleneck with evidence_count=1 on a 7-row dataset is noise, not a
finding — the tool says so rather than leaving that judgment to the reader.
"""

from backend.coverage.alias_discovery import discover_alias_candidates
from backend.coverage.analysis import get_low_confidence_retrievals, get_review_required_terms, get_unmatched_terms
from backend.coverage.dictionary_expansion import build_expansion_report
from backend.coverage.metrics import compute_coverage_metrics
from backend.coverage.models import MIN_SAMPLE_SIZE_FOR_CONFIDENCE, BottleneckEntry

SEP = "=" * 72


def build_bottleneck_report(rows: list) -> list[BottleneckEntry]:
    unmatched = get_unmatched_terms(rows)
    review_required = get_review_required_terms(rows)
    low_confidence = get_low_confidence_retrievals(rows)
    aliases = discover_alias_candidates(rows)
    metrics = compute_coverage_metrics(rows)

    entries = []

    if unmatched:
        top = unmatched[0]
        entries.append(BottleneckEntry(
            name="Dictionary coverage gaps",
            estimated_impact="HIGH" if top.occurrence_count >= 5 else "MEDIUM" if top.occurrence_count >= 2 else "LOW",
            evidence_count=sum(s.occurrence_count for s in unmatched),
            description=(
                f"{len(unmatched)} distinct unmatched normalized term(s); "
                f"most frequent: {top.normalized_term!r} ({top.occurrence_count}x, "
                f"best similarity seen {top.best_similarity_seen:.3f})"
            ),
        ))

    if review_required:
        top = review_required[0]
        entries.append(BottleneckEntry(
            name="Ambiguous / review-required corrections",
            estimated_impact="HIGH" if top.occurrence_count >= 5 else "MEDIUM" if top.occurrence_count >= 2 else "LOW",
            evidence_count=sum(s.occurrence_count for s in review_required),
            description=(
                f"{len(review_required)} distinct raw term(s) repeatedly flagged ambiguous; "
                f"most frequent: {top.raw_term!r} ({top.occurrence_count}x)"
            ),
        ))

    if aliases:
        top = aliases[0]
        entries.append(BottleneckEntry(
            name="Missing aliases (weak-but-consistent retrieval)",
            estimated_impact="HIGH" if top.supporting_evidence_count >= 5 else "MEDIUM" if top.supporting_evidence_count >= 2 else "LOW",
            evidence_count=sum(s.supporting_evidence_count for s in aliases),
            description=(
                f"{len(aliases)} suggested alias(es); top: {top.suggested_alias!r} -> "
                f"{top.canonical_term!r} ({top.supporting_evidence_count}x evidence, "
                f"avg sim {top.avg_similarity:.3f})"
            ),
        ))

    if metrics.total_candidates > 0:
        entries.append(BottleneckEntry(
            name="Overall coverage gap rate",
            estimated_impact="HIGH" if metrics.coverage_gap_rate > 0.2 else "MEDIUM" if metrics.coverage_gap_rate > 0.05 else "LOW",
            evidence_count=metrics.total_candidates,
            description=f"{metrics.coverage_gap_rate:.1%} of all candidates ended up ignored "
                        f"(out of {metrics.total_candidates} logged)",
        ))

    entries.sort(key=lambda e: {"HIGH": 0, "MEDIUM": 1, "LOW": 2}[e.estimated_impact])
    return entries


def print_dashboard(rows: list) -> None:
    total = len(rows)
    print(f"\n{SEP}\nBOTTLENECK DASHBOARD\n{SEP}")
    print(f"Total logged candidates: {total}\n")

    if total < MIN_SAMPLE_SIZE_FOR_CONFIDENCE:
        print(f"*** WARNING: sample size ({total}) is below the minimum for confident")
        print(f"*** frequency-ranked findings ({MIN_SAMPLE_SIZE_FOR_CONFIDENCE}). Everything below")
        print(f"*** is a SMOKE TEST of the tooling, not a real coverage finding.\n")

    entries = build_bottleneck_report(rows)
    if not entries:
        print("No bottlenecks detected in current data.")
        print(SEP)
        return

    for e in entries:
        print(f"[{e.estimated_impact:6}] {e.name}")
        print(f"         evidence_count={e.evidence_count}")
        print(f"         {e.description}")
        print()

    print(SEP)
