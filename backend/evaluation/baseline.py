"""
Save/load EvalReport baselines and diff two reports case-by-case.

Diffing is at the term-outcome level, not just aggregate metrics — so a
regression in one specific case is visible even if the overall average
looks unchanged or improved.
"""

import json
from dataclasses import asdict
from pathlib import Path

from backend.evaluation.models import (
    OUTCOME_CORRECT_AUTO_CORRECT,
    OUTCOME_CORRECTLY_FLAGGED,
    OUTCOME_CORRECTLY_IGNORED,
    EvalReport,
    StageMetrics,
    TermOutcome,
)

_GOOD_OUTCOMES = {OUTCOME_CORRECT_AUTO_CORRECT, OUTCOME_CORRECTLY_FLAGGED, OUTCOME_CORRECTLY_IGNORED}


def save_report(path: Path, report: EvalReport) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(report), f, indent=2, ensure_ascii=False)


def load_report(path: Path) -> EvalReport:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return EvalReport(
        eval_set_version=raw["eval_set_version"],
        pipeline_version=raw["pipeline_version"],
        timestamp=raw["timestamp"],
        num_cases=raw["num_cases"],
        term_outcomes=[TermOutcome(**t) for t in raw["term_outcomes"]],
        stage_metrics=StageMetrics(**raw["stage_metrics"]),
        confusion_counts=raw["confusion_counts"],
        failure_category_counts=raw["failure_category_counts"],
        wrong_auto_correct_rate=raw["wrong_auto_correct_rate"],
    )


def _outcome_key(t: TermOutcome) -> tuple:
    return (t.case_id, t.raw_span)


def diff_reports(baseline: EvalReport, candidate: EvalReport) -> dict:
    """
    Compare a candidate run against a frozen baseline. Returns a dict with:
      - regressed: cases that flipped from a good outcome to a bad one
      - improved: cases that flipped from a bad outcome to a good one
      - unchanged_count
      - metric_deltas: per-StageMetrics-field delta
      - safety_gate: whether wrong_auto_correct_rate increased (hard-fail signal)
    """
    baseline_by_key = {_outcome_key(t): t for t in baseline.term_outcomes}
    candidate_by_key = {_outcome_key(t): t for t in candidate.term_outcomes}

    regressed = []
    improved = []
    unchanged_count = 0

    for key, cand_term in candidate_by_key.items():
        base_term = baseline_by_key.get(key)
        if base_term is None:
            continue  # new case, not a regression/improvement by definition

        base_good = base_term.outcome in _GOOD_OUTCOMES
        cand_good = cand_term.outcome in _GOOD_OUTCOMES

        if base_good and not cand_good:
            regressed.append({"case_id": key[0], "raw_span": key[1],
                               "before": base_term.outcome, "after": cand_term.outcome})
        elif not base_good and cand_good:
            improved.append({"case_id": key[0], "raw_span": key[1],
                              "before": base_term.outcome, "after": cand_term.outcome})
        else:
            unchanged_count += 1

    metric_deltas = {
        field: getattr(candidate.stage_metrics, field) - getattr(baseline.stage_metrics, field)
        for field in vars(candidate.stage_metrics)
        if not (getattr(candidate.stage_metrics, field) != getattr(candidate.stage_metrics, field))  # skip NaN
    }

    safety_gate_failed = candidate.wrong_auto_correct_rate > baseline.wrong_auto_correct_rate

    return {
        "regressed": regressed,
        "improved": improved,
        "unchanged_count": unchanged_count,
        "metric_deltas": metric_deltas,
        "baseline_wrong_auto_correct_rate": baseline.wrong_auto_correct_rate,
        "candidate_wrong_auto_correct_rate": candidate.wrong_auto_correct_rate,
        "safety_gate_failed": safety_gate_failed,
    }
