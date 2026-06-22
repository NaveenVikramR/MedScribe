"""
Phase 5 — Review prioritization: weighted flag detection + queue ordering.

Weights as specified:
    review_required       = 5
    low_margin             = 4
    flagged                = 4
    multiple_corrections   = 2
    identity_protection    = 1
"""

from backend.validation.models import PRIORITY_WEIGHTS

LOW_MARGIN_THRESHOLD = 0.05
MULTIPLE_CORRECTIONS_THRESHOLD = 2


def detect_priority_flags(
    case_rows: list,
    margin_threshold: float = LOW_MARGIN_THRESHOLD,
) -> list[str]:
    """
    case_rows: all extraction_audit_log rows for one transcript_id.
    Each of the 5 triggers is checked independently — e.g. low_margin checks
    the raw margin value on every row, not just rows whose final action
    happened to be review_required (a candidate can have a low margin
    without ever reaching the margin-gated decision branch).
    """
    flags = []

    if any(r["action"] == "review_required" for r in case_rows):
        flags.append("review_required")

    if any(
        r["margin"] is not None and r["margin"] < margin_threshold
        for r in case_rows
    ):
        flags.append("low_margin")

    if any(r["action"] == "flagged" for r in case_rows):
        flags.append("flagged")

    if sum(1 for r in case_rows if r["action"] == "corrected") >= MULTIPLE_CORRECTIONS_THRESHOLD:
        flags.append("multiple_corrections")

    if any(r["identity_protected"] for r in case_rows):
        flags.append("identity_protection")

    return flags


def compute_priority_score(flags: list[str]) -> int:
    return sum(PRIORITY_WEIGHTS.get(f, 0) for f in flags)


def build_review_queue(packages: list) -> list:
    """Returns packages sorted by priority_score, highest first."""
    return sorted(packages, key=lambda p: p.priority_score, reverse=True)
