"""
ARCHIVED — historical milestone script, not part of the running app. Kept for provenance; not maintained, and any relative paths assume the old repo-root layout.

Phase 1-3 verification: real Groq extraction + real RAG + identity protection
+ margin gating, against the seed dataset. Logs to the audit SQLite DB and
prints the eval report — this is the definitive check of whether identity
protection actually fixes the jet lag / Metformin spurious_auto_correct cases.
"""

import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from dotenv import load_dotenv
load_dotenv()

import logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

from pathlib import Path

from backend.correction.models import CorrectionConfig
from backend.correction.service import correct_transcript
from backend.evaluation.baseline import save_report
from backend.evaluation.dataset import load_eval_cases
from backend.evaluation.runner import run_eval
from backend.extraction.audit_log import log_audit_entries

DATASET_PATH = Path("eval_data/seed_dataset.json")
cases = load_eval_cases(DATASET_PATH)
print(f"Loaded {len(cases)} eval cases.\n")

report = run_eval(cases, eval_set_version="seed-v1", pipeline_version="phase1-3-guardrails")

for case in cases:
    result = correct_transcript(case.whisper_transcript, CorrectionConfig())
    log_audit_entries(
        "groq", result.audit_log,
        transcript_id=case.case_id, transcript_text=case.whisper_transcript,
    )

SEP = "=" * 70
print(f"\n{SEP}\nEVAL REPORT\n{SEP}")
print(f"Cases: {report.num_cases}\n")
print("Confusion counts:")
for outcome, count in sorted(report.confusion_counts.items()):
    print(f"  {outcome:25} {count}")
print(f"\nFailure categories:")
for cat, count in sorted(report.failure_category_counts.items()):
    print(f"  {cat:25} {count}")
m = report.stage_metrics
print(f"\nStage metrics:")
print(f"  extraction_recall        {m.extraction_recall:.3f}")
print(f"  extraction_precision     {m.extraction_precision:.3f}")
print(f"  normalization_accuracy   {m.normalization_accuracy:.3f}")
print(f"  retrieval_accuracy_at_1  {m.retrieval_accuracy_at_1:.3f}")
print(f"  retrieval_recall_at_k    {m.retrieval_recall_at_k:.3f}")
print(f"  alias_contribution_rate  {m.alias_contribution_rate:.3f}")
print(f"\nSAFETY METRIC — wrong_auto_correct_rate: {report.wrong_auto_correct_rate:.3f}")

print(f"\nPer-term outcomes:")
for t in report.term_outcomes:
    print(f"  [{t.case_id}] {t.raw_span!r:22} -> {t.outcome:22} "
          f"(action={t.actual_action}, matched={t.actual_corrected_term}, via={t.matched_via})")
print(SEP)

save_report(Path("eval_data/baselines/baseline.json"), report)
print("\nBaseline saved.")
