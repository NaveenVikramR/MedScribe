"""
Task D — Eval set growth from production audit logs.

Important honesty constraint: this does NOT auto-generate ground truth.
The transcript text comes for free from logged production traffic (no manual
transcript creation needed — that's the actual goal), but the LABELS
(expected_normalized, expected_canonical_term, should_correct) are the
system's own guesses, not verified facts. A human must confirm or correct
each draft before backend.coverage.promote.promote_to_seed_dataset moves it
into the trusted eval set.

Sampling is prioritized toward the cases most worth a reviewer's time —
review_required and ignored candidates — per the active-learning principle
established earlier: confidently-corrected cases are statistically more
likely already right, so spend review effort on the ambiguous ones first.
"""

import json
from collections import defaultdict
from pathlib import Path

from backend.coverage.models import DraftEvalCase

_PRIORITY_ORDER = {"review_required": 0, "ignored": 1, "flagged": 2, "corrected": 3, "identity_protected": 4}


def _priority_reason(actions: set[str]) -> str:
    if "review_required" in actions:
        return "contains a review_required candidate (ambiguous margin)"
    if "ignored" in actions:
        return "contains an ignored candidate (possible coverage gap)"
    if "flagged" in actions:
        return "contains a flagged candidate (moderate similarity)"
    return "routine — low review priority"


def generate_draft_eval_cases(
    rows: list,
    limit: int = 100,
) -> list[DraftEvalCase]:
    """
    Groups audit rows by transcript_id, builds one draft case per transcript,
    and sorts so the most review-worthy transcripts (by action priority) come
    first. Rows without transcript_text are skipped — there's nothing to
    reconstruct an eval case from.
    """
    by_transcript: dict[str, list] = defaultdict(list)
    for r in rows:
        if r["transcript_id"] and r["transcript_text"]:
            by_transcript[r["transcript_id"]].append(r)

    drafts = []
    for transcript_id, group in by_transcript.items():
        actions = {r["action"] for r in group}
        best_action_rank = min(_PRIORITY_ORDER.get(a, 5) for a in actions)

        suggested_terms = [
            {
                "raw_span": r["raw_term"],
                "expected_normalized": r["normalized_term"],
                "expected_canonical_term": r["retrieved_candidate"],
                "category": None,
                "should_correct": r["action"] in ("corrected", "review_required", "flagged"),
                "error_type": "unknown",
                "_system_action": r["action"],
                "_system_score": r["score"],
            }
            for r in group
        ]

        drafts.append(
            DraftEvalCase(
                case_id=f"draft_{transcript_id}",
                whisper_transcript=group[0]["transcript_text"],
                suggested_expected_terms=suggested_terms,
                priority_reason=_priority_reason(actions),
                status="needs_review",
            )
        )
        drafts.sort(key=lambda d: _PRIORITY_ORDER.get(
            next(t["_system_action"] for t in d.suggested_expected_terms), 5
        ))

    return drafts[:limit]


def save_draft_cases(drafts: list[DraftEvalCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "case_id": d.case_id,
            "whisper_transcript": d.whisper_transcript,
            "suggested_expected_terms": d.suggested_expected_terms,
            "priority_reason": d.priority_reason,
            "status": d.status,
            "source": d.source,
        }
        for d in drafts
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
