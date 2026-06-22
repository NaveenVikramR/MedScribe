"""
Task E — Coverage metrics, computed from the audit log and tracked over time
as a JSON-lines history so trends are visible across runs.

Honesty note: these are descriptive production-monitoring metrics (same
category as backend.evaluation.audit_report), not accuracy against ground
truth. dictionary_hit_rate measures "how often did we auto-correct", not
"how often were we right" — those are only the same thing if every
auto-correction is actually correct, which is exactly what a labeled eval
run (backend.evaluation.run_cli) is needed to confirm.
"""

import datetime
import json
from pathlib import Path

from backend.coverage.models import CoverageMetrics

DEFAULT_HISTORY_PATH = Path(__file__).parents[2] / "eval_data" / "coverage_metrics_history.jsonl"


def _safe_div(num: float, denom: float) -> float:
    return num / denom if denom else float("nan")


def compute_coverage_metrics(rows: list) -> CoverageMetrics:
    total = len(rows)
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

    if total == 0:
        return CoverageMetrics(
            timestamp=timestamp, total_candidates=0,
            dictionary_hit_rate=float("nan"), alias_hit_rate=float("nan"),
            review_required_rate=float("nan"), coverage_gap_rate=float("nan"),
        )

    corrected = sum(1 for r in rows if r["accepted"])
    successful = sum(1 for r in rows if r["accepted"] or r["review_required"])
    alias_matched = sum(
        1 for r in rows if r["matched_via"] == "alias" and (r["accepted"] or r["review_required"])
    )
    review_required = sum(1 for r in rows if r["review_required"])
    coverage_gap = sum(1 for r in rows if r["action"] == "ignored")

    return CoverageMetrics(
        timestamp=timestamp,
        total_candidates=total,
        dictionary_hit_rate=_safe_div(corrected, total),
        alias_hit_rate=_safe_div(alias_matched, successful),
        review_required_rate=_safe_div(review_required, total),
        coverage_gap_rate=_safe_div(coverage_gap, total),
    )


def save_metrics_snapshot(metrics: CoverageMetrics, path: Path = DEFAULT_HISTORY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(vars(metrics)) + "\n")


def load_metrics_history(path: Path = DEFAULT_HISTORY_PATH) -> list[CoverageMetrics]:
    if not path.exists():
        return []
    history = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                history.append(CoverageMetrics(**json.loads(line)))
    return history
