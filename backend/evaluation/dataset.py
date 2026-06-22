"""
Load/save eval cases as JSON.
"""

import json
from pathlib import Path

from backend.evaluation.models import EvalCase, ExpectedTerm


def load_eval_cases(path: Path) -> list[EvalCase]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    cases = []
    for c in raw["cases"]:
        terms = [ExpectedTerm(**t) for t in c.get("expected_terms", [])]
        cases.append(
            EvalCase(
                case_id=c["case_id"],
                source=c["source"],
                whisper_transcript=c["whisper_transcript"],
                ground_truth_transcript=c["ground_truth_transcript"],
                expected_terms=terms,
                tags=c.get("tags", []),
                notes=c.get("notes", ""),
                audio_path=c.get("audio_path"),
            )
        )
    return cases


def save_eval_cases(path: Path, version: str, cases: list[EvalCase]) -> None:
    payload = {
        "eval_set_version": version,
        "cases": [
            {
                "case_id": c.case_id,
                "source": c.source,
                "whisper_transcript": c.whisper_transcript,
                "ground_truth_transcript": c.ground_truth_transcript,
                "expected_terms": [vars(t) for t in c.expected_terms],
                "tags": c.tags,
                "notes": c.notes,
                "audio_path": c.audio_path,
            }
            for c in cases
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
