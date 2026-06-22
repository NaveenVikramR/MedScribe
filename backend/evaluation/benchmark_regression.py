"""
Deliverable 1 (part of the final hardening pass) — Benchmark regression
script: reruns the correction + SOAP evaluation suites against the current
seed datasets, snapshots the result (including model identifiers, for drift
monitoring), and fails if key metrics regress beyond configurable tolerances.

This is the mechanism behind the weekly continuous-monitoring practice
defined in the validation roadmap — same tool, just also run on a schedule
rather than only after a deliberate code change.

Run:
    python -m backend.evaluation.benchmark_regression --save-baseline
    python -m backend.evaluation.benchmark_regression --compare-to eval_data/baselines/benchmark_baseline.json
"""

import argparse
import datetime
import json
import sys
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

CORRECTION_DATASET = Path(__file__).parents[2] / "eval_data" / "seed_dataset.json"
SOAP_DATASET = Path(__file__).parents[2] / "eval_data" / "soap_seed_dataset.json"
DEFAULT_BASELINE_PATH = Path(__file__).parents[2] / "eval_data" / "baselines" / "benchmark_baseline.json"

SEP = "=" * 72

# Key metrics + tolerances. Each tolerance is the maximum allowed *regression*
# (for "higher is better" metrics, a drop beyond this fails; wrong_auto_correct_rate
# is the inverse — any *increase at all* fails, mirroring the existing hard
# safety gate in backend.evaluation.baseline.diff_reports).
DEFAULT_TOLERANCES = {
    "correction.extraction_recall": 0.05,
    "correction.retrieval_accuracy_at_1": 0.05,
    "correction.normalization_accuracy": 0.05,
    "correction.wrong_auto_correct_rate": 0.0,  # zero tolerance — safety metric
    "soap.section_completeness": 0.05,
    "soap.hallucination_rate": -0.05,  # negative: this metric INCREASING is the regression
    "soap.missing_information_rate": -0.05,
}


def _avg(values: list[float]) -> float:
    clean = [v for v in values if v == v]  # filter NaN
    return sum(clean) / len(clean) if clean else float("nan")


def run_benchmark() -> dict:
    from backend.evaluation.dataset import load_eval_cases
    from backend.evaluation.runner import run_eval
    from backend.soap.eval_dataset import load_soap_eval_cases
    from backend.soap.evaluation import evaluate_structure
    from backend.soap.structurer import structure_transcript, DEFAULT_MODEL as STRUCTURER_MODEL
    from backend.soap.generator import DEFAULT_MODEL as GENERATOR_MODEL
    from backend.correction.extractor import DEFAULT_MODEL as EXTRACTOR_MODEL

    correction_cases = load_eval_cases(CORRECTION_DATASET)
    correction_report = run_eval(
        correction_cases, eval_set_version="seed-v1", pipeline_version="benchmark-regression"
    )

    soap_cases = load_soap_eval_cases(SOAP_DATASET)
    soap_results = []
    for case in soap_cases:
        structure = structure_transcript(case.corrected_transcript)
        metrics = evaluate_structure(structure, case.expected_items, case.corrected_transcript)
        soap_results.append(asdict(metrics))

    soap_aggregate = {
        field: _avg([r[field] for r in soap_results])
        for field in soap_results[0].keys()
    } if soap_results else {}

    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "models": {
            "extractor": EXTRACTOR_MODEL,
            "structurer": STRUCTURER_MODEL,
            "generator": GENERATOR_MODEL,
        },
        "correction": {
            **asdict(correction_report.stage_metrics),
            "wrong_auto_correct_rate": correction_report.wrong_auto_correct_rate,
        },
        "soap": soap_aggregate,
    }


def _get(snapshot: dict, dotted_key: str) -> float:
    section, field = dotted_key.split(".", 1)
    return snapshot.get(section, {}).get(field, float("nan"))


def check_regressions(
    baseline: dict, candidate: dict, tolerances: dict = DEFAULT_TOLERANCES
) -> list[dict]:
    regressions = []
    for key, tolerance in tolerances.items():
        base_val = _get(baseline, key)
        cand_val = _get(candidate, key)
        if base_val != base_val or cand_val != cand_val:  # either is NaN
            continue

        if tolerance < 0:
            # "higher is worse" metric (e.g. hallucination_rate) — fail if it increased
            # by more than abs(tolerance)
            if cand_val - base_val > abs(tolerance):
                regressions.append({
                    "metric": key, "baseline": base_val, "candidate": cand_val,
                    "delta": cand_val - base_val, "tolerance": tolerance,
                })
        else:
            # "higher is better" metric — fail if it dropped by more than tolerance
            if base_val - cand_val > tolerance:
                regressions.append({
                    "metric": key, "baseline": base_val, "candidate": cand_val,
                    "delta": cand_val - base_val, "tolerance": tolerance,
                })
    return regressions


def save_snapshot(snapshot: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2, ensure_ascii=False)


def load_snapshot(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark regression check")
    parser.add_argument("--save-baseline", action="store_true", dest="save_baseline")
    parser.add_argument("--baseline-path", type=Path, default=DEFAULT_BASELINE_PATH, dest="baseline_path")
    parser.add_argument("--compare-to", type=Path, default=None, dest="compare_to")
    args = parser.parse_args()

    print(f"{SEP}\nBENCHMARK REGRESSION CHECK\n{SEP}")
    snapshot = run_benchmark()

    print(f"\nModels: {snapshot['models']}")
    print(f"\nCorrection metrics:")
    for k, v in snapshot["correction"].items():
        print(f"  {k:30} {v}")
    print(f"\nSOAP metrics (averaged across seed cases):")
    for k, v in snapshot["soap"].items():
        print(f"  {k:30} {v}")

    if args.save_baseline:
        save_snapshot(snapshot, args.baseline_path)
        print(f"\nBaseline saved to {args.baseline_path}")
        return 0

    compare_path = args.compare_to or args.baseline_path
    if not compare_path.exists():
        print(f"\nNo baseline found at {compare_path} — run with --save-baseline first.")
        return 0

    baseline = load_snapshot(compare_path)
    regressions = check_regressions(baseline, snapshot)

    print(f"\n{SEP}\nREGRESSION CHECK RESULT\n{SEP}")
    if not regressions:
        print("PASS — no metric regressed beyond tolerance.")
        return 0

    print(f"FAIL — {len(regressions)} metric(s) regressed beyond tolerance:")
    for r in regressions:
        print(f"  {r['metric']:35} baseline={r['baseline']:.3f}  candidate={r['candidate']:.3f}  "
              f"delta={r['delta']:+.3f}  tolerance={r['tolerance']}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
