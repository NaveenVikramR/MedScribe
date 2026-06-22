"""
A/B comparison: GroqExtractor (production) vs. MedicalNERExtractor (experimental).

Reuses the existing eval framework (backend.evaluation.runner.run_eval) for
metrics — recall, precision, normalization accuracy, retrieval@1, recall@k,
wrong_auto_correct_rate — rather than duplicating that logic. Adds audit
logging (SQLite) and latency benchmarking on top.

Run:
    python -m backend.extraction.run_comparison
"""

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
logging.getLogger("transformers").setLevel(logging.WARNING)

log = logging.getLogger(__name__)

DATASET_PATH = Path(__file__).parents[3] / "eval_data" / "seed_dataset.json"
SEP = "=" * 72


def main() -> int:
    from backend.evaluation.dataset import load_eval_cases
    from backend.evaluation.runner import run_eval
    from backend.extraction.audit_log import log_audit_entries
    from backend.extraction.benchmark import benchmark_extractor
    from backend.extraction.groq_extractor import GroqExtractor
    from backend.extraction.experimental.medical_ner_extractor import MedicalNERExtractor

    cases = load_eval_cases(DATASET_PATH)
    log.info("Loaded %d eval cases.", len(cases))

    extractors = [GroqExtractor(), MedicalNERExtractor()]

    reports = {}
    benchmarks = {}

    for extractor in extractors:
        log.info("Running eval for extractor: %s", extractor.name)
        report = run_eval(
            cases,
            _extract_fn=extractor.extract,
            eval_set_version="seed-v1",
            pipeline_version=f"extractor-comparison:{extractor.name}",
        )
        reports[extractor.name] = report

        # Audit log every case's result
        from backend.correction.models import CorrectionConfig
        from backend.correction.service import correct_transcript

        for case in cases:
            result = correct_transcript(
                case.whisper_transcript, CorrectionConfig(), _extract_fn=extractor.extract
            )
            log_audit_entries(
                extractor.name, result.audit_log,
                transcript_id=case.case_id, transcript_text=case.whisper_transcript,
            )

        log.info("Benchmarking extractor: %s", extractor.name)
        bench = benchmark_extractor(extractor, [c.whisper_transcript for c in cases])
        benchmarks[extractor.name] = bench

    _print_comparison(reports, benchmarks)
    return 0


def _print_comparison(reports: dict, benchmarks: dict) -> None:
    print(f"\n{SEP}\nEXTRACTOR A/B COMPARISON\n{SEP}")

    header = f"{'Metric':30}" + "".join(f"{name:>20}" for name in reports)
    print(header)
    print("-" * len(header))

    metric_fields = [
        "extraction_recall",
        "extraction_precision",
        "normalization_accuracy",
        "retrieval_accuracy_at_1",
        "retrieval_recall_at_k",
    ]
    for field in metric_fields:
        row = f"{field:30}"
        for name, report in reports.items():
            row += f"{getattr(report.stage_metrics, field):>20.3f}"
        print(row)

    row = f"{'wrong_auto_correct_rate':30}"
    for name, report in reports.items():
        row += f"{report.wrong_auto_correct_rate:>20.3f}"
    print(row)

    print(f"\n{'Latency / throughput':30}")
    row = f"{'avg_extraction_latency_s':30}"
    for name, bench in benchmarks.items():
        row += f"{bench.avg_extraction_latency_s:>20.3f}"
    print(row)

    row = f"{'avg_end_to_end_latency_s':30}"
    for name, bench in benchmarks.items():
        row += f"{bench.avg_end_to_end_latency_s:>20.3f}"
    print(row)

    row = f"{'avg_candidates_per_transcript':30}"
    for name, bench in benchmarks.items():
        row += f"{bench.avg_candidates_per_transcript:>20.3f}"
    print(row)

    print(SEP)


if __name__ == "__main__":
    sys.exit(main())
