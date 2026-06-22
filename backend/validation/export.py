"""
Phase 1 — Export ReviewPackages: one JSON file per case in a dedicated
directory, plus a flattened CSV summary across all packages.
"""

import csv
import json
from dataclasses import asdict
from pathlib import Path

from backend.validation.models import ReviewPackage

DEFAULT_PACKAGES_DIR = Path(__file__).parents[2] / "eval_data" / "review_packages"
DEFAULT_CSV_PATH = Path(__file__).parents[2] / "eval_data" / "review_packages_summary.csv"


def save_review_package(package: ReviewPackage, directory: Path = DEFAULT_PACKAGES_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{package.case_id}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(package), f, indent=2, ensure_ascii=False)
    return path


def save_all_review_packages(
    packages: list[ReviewPackage], directory: Path = DEFAULT_PACKAGES_DIR
) -> list[Path]:
    return [save_review_package(p, directory) for p in packages]


def load_review_package(path: Path) -> ReviewPackage:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    from backend.validation.models import AuditSummary, CorrectionRecord, ReviewRequiredItem

    return ReviewPackage(
        case_id=raw["case_id"],
        raw_transcript=raw["raw_transcript"],
        corrected_transcript=raw["corrected_transcript"],
        corrections=[CorrectionRecord(**c) for c in raw["corrections"]],
        structured_output=raw["structured_output"],
        soap_note=raw["soap_note"],
        review_required_items=[ReviewRequiredItem(**r) for r in raw["review_required_items"]],
        audit_summary=AuditSummary(**raw["audit_summary"]) if raw["audit_summary"] else None,
        priority_flags=raw["priority_flags"],
        priority_score=raw["priority_score"],
        created_at=raw["created_at"],
    )


def load_all_review_packages(directory: Path = DEFAULT_PACKAGES_DIR) -> list[ReviewPackage]:
    if not directory.exists():
        return []
    return [load_review_package(p) for p in sorted(directory.glob("*.json"))]


def export_csv_summary(
    packages: list[ReviewPackage], path: Path = DEFAULT_CSV_PATH
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id", "num_corrections", "num_review_required_items",
        "total_candidates", "corrected_count", "flagged_count",
        "review_required_count", "identity_protected_count", "ignored_count",
        "alias_matched_count", "priority_flags", "priority_score", "created_at",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in packages:
            summary = p.audit_summary
            writer.writerow(
                {
                    "case_id": p.case_id,
                    "num_corrections": len(p.corrections),
                    "num_review_required_items": len(p.review_required_items),
                    "total_candidates": summary.total_candidates if summary else 0,
                    "corrected_count": summary.corrected_count if summary else 0,
                    "flagged_count": summary.flagged_count if summary else 0,
                    "review_required_count": summary.review_required_count if summary else 0,
                    "identity_protected_count": summary.identity_protected_count if summary else 0,
                    "ignored_count": summary.ignored_count if summary else 0,
                    "alias_matched_count": summary.alias_matched_count if summary else 0,
                    "priority_flags": "|".join(p.priority_flags),
                    "priority_score": p.priority_score,
                    "created_at": p.created_at,
                }
            )
    return path
