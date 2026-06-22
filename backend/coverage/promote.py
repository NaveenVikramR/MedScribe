"""
Promotes a human-reviewed draft eval case into the trusted seed dataset.

This is the gate between "system suggested this" and "this is ground truth" —
nothing reaches eval_data/seed_dataset.json without a human supplying/confirming
expected_canonical_id, category, and should_correct for each term.
"""

import json
from pathlib import Path

from backend.evaluation.models import EvalCase, ExpectedTerm


def promote_to_seed_dataset(
    confirmed_case: EvalCase,
    seed_dataset_path: Path,
) -> None:
    with open(seed_dataset_path, encoding="utf-8") as f:
        payload = json.load(f)

    existing_ids = {c["case_id"] for c in payload["cases"]}
    if confirmed_case.case_id in existing_ids:
        raise ValueError(f"case_id {confirmed_case.case_id!r} already exists in seed dataset.")

    payload["cases"].append(
        {
            "case_id": confirmed_case.case_id,
            "source": confirmed_case.source,
            "whisper_transcript": confirmed_case.whisper_transcript,
            "ground_truth_transcript": confirmed_case.ground_truth_transcript,
            "expected_terms": [vars(t) for t in confirmed_case.expected_terms],
            "tags": confirmed_case.tags,
            "notes": confirmed_case.notes,
            "audio_path": confirmed_case.audio_path,
        }
    )

    with open(seed_dataset_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
