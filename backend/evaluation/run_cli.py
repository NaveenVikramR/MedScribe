"""
CLI entrypoint for running the eval suite against the real pipeline
(live Gemini extraction + live Postgres/pgvector retrieval).

Run:
    python -m backend.evaluation.run_cli
    python -m backend.evaluation.run_cli --save-baseline
    python -m backend.evaluation.run_cli --compare-to eval_data/baselines/baseline.json
"""

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

log = logging.getLogger(__name__)

DEFAULT_DATASET = Path(__file__).parents[2] / "eval_data" / "seed_dataset.json"
DEFAULT_BASELINE = Path(__file__).parents[2] / "eval_data" / "baselines" / "baseline.json"

SEP = "=" * 70


def _print_report(report) -> None:
    print(f"\n{SEP}\nEVAL REPORT — {report.eval_set_version} / {report.pipeline_version}\n{SEP}")
    print(f"Cases: {report.num_cases}\n")

    print("Confusion counts:")
    for outcome, count in sorted(report.confusion_counts.items()):
        print(f"  {outcome:25} {count}")

    print(f"\nFailure categories:")
    for category, count in sorted(report.failure_category_counts.items()):
        print(f"  {category:25} {count}")

    print(f"\nStage metrics:")
    m = report.stage_metrics
    print(f"  extraction_recall        {m.extraction_recall:.3f}")
    print(f"  extraction_precision     {m.extraction_precision:.3f}")
    print(f"  normalization_accuracy   {m.normalization_accuracy:.3f}")
    print(f"  retrieval_accuracy_at_1  {m.retrieval_accuracy_at_1:.3f}")
    print(f"  retrieval_recall_at_k    {m.retrieval_recall_at_k:.3f}")
    print(f"  alias_contribution_rate  {m.alias_contribution_rate:.3f}")
    print(f"  raw_term_fidelity_rate   not measurable (needs extractor.py instrumentation)")

    print(f"\nSAFETY METRIC — wrong_auto_correct_rate: {report.wrong_auto_correct_rate:.3f}")
    print(SEP)


def _print_diff(diff: dict) -> None:
    print(f"\n{SEP}\nBASELINE COMPARISON\n{SEP}")
    print(f"Unchanged: {diff['unchanged_count']}")

    print(f"\nRegressed ({len(diff['regressed'])}):")
    for r in diff["regressed"]:
        print(f"  [{r['case_id']}] {r['raw_span']!r}: {r['before']} -> {r['after']}")

    print(f"\nImproved ({len(diff['improved'])}):")
    for r in diff["improved"]:
        print(f"  [{r['case_id']}] {r['raw_span']!r}: {r['before']} -> {r['after']}")

    print(f"\nWrong-auto-correct rate: {diff['baseline_wrong_auto_correct_rate']:.3f} -> "
          f"{diff['candidate_wrong_auto_correct_rate']:.3f}")

    if diff["safety_gate_failed"]:
        print(f"\n*** SAFETY GATE FAILED: wrong-auto-correct rate increased. ***")
    else:
        print(f"\nSafety gate: OK")
    print(SEP)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the correction pipeline eval suite")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--save-baseline", action="store_true", dest="save_baseline")
    parser.add_argument("--baseline-path", type=Path, default=DEFAULT_BASELINE, dest="baseline_path")
    parser.add_argument("--compare-to", type=Path, default=None, dest="compare_to")
    parser.add_argument("--pipeline-version", default="dev", dest="pipeline_version")
    args = parser.parse_args()

    from backend.evaluation.baseline import diff_reports, load_report, save_report
    from backend.evaluation.dataset import load_eval_cases
    from backend.evaluation.runner import run_eval

    cases = load_eval_cases(args.dataset)
    log.info("Loaded %d eval cases from %s", len(cases), args.dataset)

    report = run_eval(
        cases,
        eval_set_version=cases and "seed-v1" or "unknown",
        pipeline_version=args.pipeline_version,
    )
    _print_report(report)

    if args.save_baseline:
        args.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        save_report(args.baseline_path, report)
        log.info("Saved baseline to %s", args.baseline_path)

    compare_path = args.compare_to or (args.baseline_path if args.baseline_path.exists() else None)
    if compare_path and compare_path.exists() and not args.save_baseline:
        baseline = load_report(compare_path)
        diff = diff_reports(baseline, report)
        _print_diff(diff)
        if diff["safety_gate_failed"]:
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
