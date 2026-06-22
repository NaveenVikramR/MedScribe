"""
Task 4 — SOAP generation evaluation tooling.

Metrics:
  - section_completeness     : fraction of sections-with-expected-content
                                where at least one expected item was found
  - medication_precision/recall, condition_precision/recall
  - hallucination_rate       : fraction of OUTPUT items not grounded in the
                                source transcript at all (proxy: case-insensitive
                                substring match — see limitation note below)
  - missing_information_rate : fraction of EXPECTED items absent from output

Limitation, stated plainly: hallucination_rate is a substring-grounding
proxy, not true hallucination detection. A correct paraphrase ("high blood
pressure" generated for a transcript that said "hypertension") would be
flagged as ungrounded even though it's accurate. This biases the metric
toward over-counting hallucinations, never under-counting — a deliberately
conservative direction for a patient-safety metric, but it means the raw
number should be read as "an upper bound on hallucination," not a precise rate.
"""

from collections import defaultdict
from dataclasses import dataclass

from backend.soap.eval_dataset import SoapExpectedItem
from backend.soap.models import ClinicalStructure

SECTIONS = [
    "medications", "conditions", "procedures", "symptoms",
    "allergies", "vitals", "assessment_items", "plan_items",
]


@dataclass
class SoapEvalMetrics:
    section_completeness: float
    medication_precision: float
    medication_recall: float
    condition_precision: float
    condition_recall: float
    hallucination_rate: float
    missing_information_rate: float


def _section_texts(structure: ClinicalStructure, section: str) -> list[str]:
    items = getattr(structure, section)
    if section == "allergies":
        return [i.allergen for i in items]
    if section in ("assessment_items", "plan_items"):
        return [i.text for i in items]
    if section == "vitals":
        return [f"{i.name} {i.value}".strip() for i in items]
    return [i.name for i in items]  # medications, conditions, procedures, symptoms


def _fuzzy_match(a: str, b: str) -> bool:
    a, b = a.lower().strip(), b.lower().strip()
    if not a or not b:
        return False
    return a == b or a in b or b in a


def _precision_recall(output_texts: list[str], expected_texts: list[str]) -> tuple[float, float]:
    if not expected_texts:
        return float("nan"), float("nan")
    matched_output = sum(1 for o in output_texts if any(_fuzzy_match(o, e) for e in expected_texts))
    matched_expected = sum(1 for e in expected_texts if any(_fuzzy_match(o, e) for o in output_texts))
    precision = matched_output / len(output_texts) if output_texts else 0.0
    recall = matched_expected / len(expected_texts)
    return precision, recall


def _is_grounded(text: str, transcript: str) -> bool:
    return text.lower().strip() in transcript.lower()


def evaluate_structure(
    structure: ClinicalStructure,
    expected_items: list[SoapExpectedItem],
    corrected_transcript: str,
) -> SoapEvalMetrics:
    expected_by_section: dict[str, list[str]] = defaultdict(list)
    for item in expected_items:
        expected_by_section[item.section].append(item.value)

    section_satisfied: list[bool] = []
    all_output_texts: list[str] = []
    missing_count = 0
    total_expected = 0

    med_precision = med_recall = float("nan")
    cond_precision = cond_recall = float("nan")

    for section in SECTIONS:
        output_texts = _section_texts(structure, section)
        expected_texts = expected_by_section.get(section, [])
        all_output_texts.extend(output_texts)

        if expected_texts:
            precision, recall = _precision_recall(output_texts, expected_texts)
            section_satisfied.append(recall > 0)
            total_expected += len(expected_texts)
            missing_count += sum(
                1 for e in expected_texts if not any(_fuzzy_match(o, e) for o in output_texts)
            )

            if section == "medications":
                med_precision, med_recall = precision, recall
            if section == "conditions":
                cond_precision, cond_recall = precision, recall

    section_completeness = (
        sum(section_satisfied) / len(section_satisfied) if section_satisfied else float("nan")
    )
    missing_information_rate = missing_count / total_expected if total_expected else float("nan")

    hallucinated = sum(1 for o in all_output_texts if not _is_grounded(o, corrected_transcript))
    hallucination_rate = (
        hallucinated / len(all_output_texts) if all_output_texts else float("nan")
    )

    return SoapEvalMetrics(
        section_completeness=section_completeness,
        medication_precision=med_precision,
        medication_recall=med_recall,
        condition_precision=cond_precision,
        condition_recall=cond_recall,
        hallucination_rate=hallucination_rate,
        missing_information_rate=missing_information_rate,
    )
