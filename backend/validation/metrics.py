"""
Phase 3 — Validation metrics, computed purely from HumanReview records
(plus the corresponding ReviewPackage.structured_output for entity-level
counts). This measures clinician acceptance, not accuracy against a
separately labeled ground truth — the human review IS the ground truth here,
which is the whole premise of the Clinical Validation phase.
"""

from collections import defaultdict
from dataclasses import dataclass

from backend.validation.models import HumanReview, ReviewPackage, SECTIONS

CLINICAL_SECTIONS = ("medications", "conditions", "allergies", "plan_items")


def _safe_div(num: float, denom: float) -> float:
    return num / denom if denom else float("nan")


@dataclass
class CorrectionMetrics:
    correction_acceptance_rate: float
    correction_edit_rate: float


@dataclass
class SoapMetrics:
    soap_acceptance_rate: float
    soap_minor_edit_rate: float
    soap_major_edit_rate: float
    soap_rejection_rate: float


@dataclass
class ClinicalMetrics:
    medication_accuracy: float
    condition_accuracy: float
    allergy_accuracy: float
    plan_accuracy: float


@dataclass
class EntityMetrics:
    section: str
    precision: float
    recall: float
    true_positives: int
    false_positives: int
    false_negatives: int


@dataclass
class OperationalMetrics:
    average_review_time: float
    average_edits_per_note: float


def compute_correction_metrics(reviews: list[HumanReview]) -> CorrectionMetrics:
    if not reviews:
        return CorrectionMetrics(float("nan"), float("nan"))
    accepted = sum(1 for r in reviews if r.correction_review.edit_type == "none")
    rate = accepted / len(reviews)
    return CorrectionMetrics(correction_acceptance_rate=rate, correction_edit_rate=1 - rate)


def compute_soap_metrics(reviews: list[HumanReview]) -> SoapMetrics:
    if not reviews:
        return SoapMetrics(*([float("nan")] * 4))
    n = len(reviews)
    counts = defaultdict(int)
    for r in reviews:
        counts[r.soap_review.edit_type] += 1
    return SoapMetrics(
        soap_acceptance_rate=counts["none"] / n,
        soap_minor_edit_rate=counts["minor"] / n,
        soap_major_edit_rate=counts["major"] / n,
        soap_rejection_rate=counts["rejected"] / n,
    )


def _case_has_section_error(review: HumanReview, section: str) -> bool:
    sr = review.soap_review
    all_items = sr.major_errors + sr.minor_edits + sr.missing_information + sr.hallucinated_information
    return any(item.section == section for item in all_items)


def compute_clinical_metrics(reviews: list[HumanReview]) -> ClinicalMetrics:
    if not reviews:
        return ClinicalMetrics(*([float("nan")] * 4))
    n = len(reviews)

    def accuracy_for(section: str) -> float:
        error_count = sum(1 for r in reviews if _case_has_section_error(r, section))
        return 1 - (error_count / n)

    return ClinicalMetrics(
        medication_accuracy=accuracy_for("medications"),
        condition_accuracy=accuracy_for("conditions"),
        allergy_accuracy=accuracy_for("allergies"),
        plan_accuracy=accuracy_for("plan_items"),
    )


def compute_entity_level_metrics(
    reviews: list[HumanReview],
    packages_by_case: dict[str, ReviewPackage],
) -> dict[str, EntityMetrics]:
    """
    Entity-level precision/recall, computed where ground truth exists:
    for a given section, the human reviewer's hallucinated_information items
    are treated as false positives among the system's output, and
    missing_information items as false negatives. Any output entity not
    flagged either way is presumed a true positive (the reviewer engaged
    with the case and didn't flag it).
    """
    results = {}
    for section in CLINICAL_SECTIONS:
        total_tp = total_fp = total_fn = 0
        for review in reviews:
            package = packages_by_case.get(review.case_id)
            if package is None:
                continue
            n_output = len(package.structured_output.get(section, []))
            h = sum(1 for i in review.soap_review.hallucinated_information if i.section == section)
            m = sum(1 for i in review.soap_review.missing_information if i.section == section)
            tp = max(n_output - h, 0)
            total_tp += tp
            total_fp += h
            total_fn += m

        results[section] = EntityMetrics(
            section=section,
            precision=_safe_div(total_tp, total_tp + total_fp),
            recall=_safe_div(total_tp, total_tp + total_fn),
            true_positives=total_tp,
            false_positives=total_fp,
            false_negatives=total_fn,
        )
    return results


def compute_operational_metrics(reviews: list[HumanReview]) -> OperationalMetrics:
    if not reviews:
        return OperationalMetrics(float("nan"), float("nan"))

    times = [r.review_time_seconds for r in reviews if r.review_time_seconds is not None]
    avg_time = sum(times) / len(times) if times else float("nan")

    edit_counts = [
        len(r.soap_review.minor_edits) + len(r.soap_review.major_errors) for r in reviews
    ]
    avg_edits = sum(edit_counts) / len(edit_counts) if edit_counts else float("nan")

    return OperationalMetrics(average_review_time=avg_time, average_edits_per_note=avg_edits)
