"""
ARCHIVED — historical milestone script, not part of the running app. Kept for provenance; not maintained, and any relative paths assume the old repo-root layout.

Runs the eval suite with a simulated Gemini extraction step (since the real
API key is still quota-blocked) but the REAL RAG retrieval + engine +
fault-tree diagnosis against the live Postgres database.

The simulated extractor returns each case's ground-truth expected_terms
verbatim — this demonstrates the full eval report and establishes a baseline
using real retrieval data, clearly distinct from a true end-to-end run.
"""

import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from dotenv import load_dotenv
load_dotenv()

import logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

from pathlib import Path

from backend.correction.models import ExtractionCandidate
from backend.evaluation.baseline import save_report
from backend.evaluation.dataset import load_eval_cases
from backend.evaluation.runner import run_eval

DATASET_PATH = Path("eval_data/seed_dataset.json")
BASELINE_PATH = Path("eval_data/baselines/baseline.json")

cases = load_eval_cases(DATASET_PATH)
print(f"Loaded {len(cases)} eval cases.\n")


def make_simulated_extractor(case_lookup):
    def simulated_extract(transcript: str) -> list[ExtractionCandidate]:
        for case in case_lookup:
            if case.whisper_transcript == transcript:
                return [
                    ExtractionCandidate(
                        raw_term=t.raw_span,
                        normalized_term=t.expected_normalized,
                        category=t.category,
                        confidence=0.95,
                    )
                    for t in case.expected_terms
                ]
        return []
    return simulated_extract


report = run_eval(
    cases,
    _extract_fn=make_simulated_extractor(cases),
    eval_set_version="seed-v1",
    pipeline_version="phase1.1+dict-fix (simulated extraction)",
)

SEP = "=" * 70
print(f"\n{SEP}\nEVAL REPORT\n{SEP}")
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

print(f"\nSAFETY METRIC — wrong_auto_correct_rate: {report.wrong_auto_correct_rate:.3f}")

print(f"\nPer-term outcomes:")
for t in report.term_outcomes:
    print(f"  [{t.case_id}] {t.raw_span!r:20} -> {t.outcome:25} "
          f"(action={t.actual_action}, matched={t.actual_corrected_term}, "
          f"failure={t.failure_category})")

print(SEP)

BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
save_report(BASELINE_PATH, report)
print(f"\nBaseline saved to {BASELINE_PATH}")
