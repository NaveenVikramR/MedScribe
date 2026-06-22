"""
Phase 4 — Validation dashboard: reports identifying recurring patterns
across human reviews.
"""

from collections import Counter, defaultdict

from backend.validation.models import HumanReview

SEP = "=" * 72


def acceptance_trend(reviews: list[HumanReview]) -> list[dict]:
    """SOAP acceptance rate bucketed by review date (YYYY-MM-DD)."""
    by_date: dict[str, list[HumanReview]] = defaultdict(list)
    for r in reviews:
        date = (r.reviewed_at or "")[:10] or "unknown"
        by_date[date].append(r)

    trend = []
    for date in sorted(by_date):
        bucket = by_date[date]
        accepted = sum(1 for r in bucket if r.soap_review.edit_type == "none")
        trend.append(
            {"date": date, "n": len(bucket), "acceptance_rate": accepted / len(bucket)}
        )
    return trend


def rejection_reasons(reviews: list[HumanReview]) -> Counter:
    rejected = [r for r in reviews if r.soap_review.edit_type == "rejected"]
    reasons = Counter()
    for r in rejected:
        for item in r.soap_review.major_errors:
            reasons[item.description] += 1
        if r.soap_review.review_notes:
            reasons[r.soap_review.review_notes] += 1
    return reasons


def most_common_correction_failures(reviews: list[HumanReview]) -> Counter:
    failures = Counter()
    for r in reviews:
        if r.correction_review.edit_type == "none":
            continue
        for edit in r.correction_review.edits:
            key = f"{edit.get('original_term')} -> {edit.get('corrected_term')}"
            failures[key] += 1
    return failures


def most_common_soap_failures(reviews: list[HumanReview]) -> Counter:
    failures = Counter()
    for r in reviews:
        sr = r.soap_review
        for item in sr.major_errors + sr.missing_information + sr.hallucinated_information:
            failures[f"[{item.section}] {item.description}"] += 1
    return failures


def most_frequently_edited_sections(reviews: list[HumanReview]) -> Counter:
    sections = Counter()
    for r in reviews:
        sr = r.soap_review
        for item in sr.minor_edits + sr.major_errors:
            sections[item.section] += 1
    return sections


def print_dashboard(reviews: list[HumanReview]) -> None:
    print(f"\n{SEP}\nVALIDATION DASHBOARD\n{SEP}")
    print(f"Total reviews: {len(reviews)}\n")

    if not reviews:
        print("No human reviews recorded yet.")
        print(SEP)
        return

    print("Acceptance trend (by review date):")
    for point in acceptance_trend(reviews):
        print(f"  {point['date']}  n={point['n']:3}  acceptance_rate={point['acceptance_rate']:.3f}")

    print("\nTop rejection reasons:")
    for reason, count in rejection_reasons(reviews).most_common(10):
        print(f"  {count:3}x  {reason}")

    print("\nMost common correction failures (clinician-reverted corrections):")
    for failure, count in most_common_correction_failures(reviews).most_common(10):
        print(f"  {count:3}x  {failure}")

    print("\nMost common SOAP failures:")
    for failure, count in most_common_soap_failures(reviews).most_common(10):
        print(f"  {count:3}x  {failure}")

    print("\nMost frequently edited sections:")
    for section, count in most_frequently_edited_sections(reviews).most_common(10):
        print(f"  {count:3}x  {section}")

    print(SEP)
