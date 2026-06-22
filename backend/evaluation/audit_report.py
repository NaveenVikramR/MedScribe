"""
Phase 3, Task 6 — Evaluation tooling derived from persisted audit logs alone
(no labeled ground truth required). This is the production-monitoring
counterpart to backend.evaluation.runner, which needs labeled eval cases.

Honesty note: without ground truth, true precision/recall/wrong_auto_correct_rate
are NOT computable from audit logs alone — only descriptive/safety statistics
are. Anything resembling a "confusion matrix" here is a distribution over
actions actually taken, not a comparison against known-correct labels. Use
backend.evaluation.runner against a labeled eval set for true accuracy metrics.

Run:
    python -m backend.evaluation.audit_report
"""

import sys
from collections import Counter
from pathlib import Path

from backend.extraction.audit_log import DEFAULT_DB_PATH, fetch_all

SEP = "=" * 72


def build_action_distribution(rows: list) -> dict[str, int]:
    """
    Reconstructs an action label per row from the boolean columns, since the
    SQLite schema stores accepted/review_required/identity_protected as flags
    rather than a single action string.
    """
    counts = Counter()
    for row in rows:
        if row["identity_protected"]:
            counts["identity_protected"] += 1
        elif row["review_required"]:
            counts["review_required"] += 1
        elif row["accepted"]:
            counts["corrected"] += 1
        else:
            counts["flagged_or_ignored"] += 1
    return dict(counts)


def compute_alias_contribution_rate(rows: list) -> float:
    successful = [r for r in rows if r["accepted"] or r["review_required"]]
    if not successful:
        return float("nan")
    alias_hits = sum(1 for r in successful if r["matched_via"] == "alias")
    return alias_hits / len(successful)


def compute_safety_signals(rows: list) -> dict:
    total = len(rows)
    return {
        "total_candidates": total,
        "auto_correct_rate": sum(1 for r in rows if r["accepted"]) / total if total else float("nan"),
        "review_required_rate": sum(1 for r in rows if r["review_required"]) / total if total else float("nan"),
        "identity_protected_rate": sum(1 for r in rows if r["identity_protected"]) / total if total else float("nan"),
    }


def build_extractor_breakdown(rows: list) -> dict[str, dict]:
    by_extractor: dict[str, list] = {}
    for r in rows:
        by_extractor.setdefault(r["extractor"], []).append(r)

    return {
        name: {
            "action_distribution": build_action_distribution(extractor_rows),
            "alias_contribution_rate": compute_alias_contribution_rate(extractor_rows),
            **compute_safety_signals(extractor_rows),
        }
        for name, extractor_rows in by_extractor.items()
    }


def main() -> int:
    rows = fetch_all(DEFAULT_DB_PATH)

    print(f"\n{SEP}\nAUDIT LOG REPORT — {DEFAULT_DB_PATH}\n{SEP}")
    print(f"Total logged candidates: {len(rows)}\n")

    if not rows:
        print("No audit log entries found. Run the pipeline with audit logging enabled first.")
        print(SEP)
        return 0

    print("NOTE: these are descriptive/safety statistics derived from production")
    print("logs, NOT precision/recall against ground truth. Use")
    print("backend.evaluation.run_cli against a labeled eval set for that.\n")

    breakdown = build_extractor_breakdown(rows)
    for extractor_name, stats in breakdown.items():
        print(f"{SEP}\nExtractor: {extractor_name}\n{SEP}")
        print("Action distribution (reconstructed confusion-style breakdown):")
        for action, count in sorted(stats["action_distribution"].items()):
            print(f"  {action:20} {count}")
        print(f"\nalias_contribution_rate   : {stats['alias_contribution_rate']:.3f}")
        print(f"auto_correct_rate         : {stats['auto_correct_rate']:.3f}")
        print(f"review_required_rate      : {stats['review_required_rate']:.3f}")
        print(f"identity_protected_rate   : {stats['identity_protected_rate']:.3f}")
        print(f"total_candidates          : {stats['total_candidates']}")
        print()

    print(SEP)
    return 0


if __name__ == "__main__":
    sys.exit(main())
