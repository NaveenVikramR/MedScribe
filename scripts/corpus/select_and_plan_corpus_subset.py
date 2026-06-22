"""
Selects a representative subset of the synthetic corpus (~20 main cases
spanning all 10 categories/difficulties + 5 ASR-stress cases) and builds a
TTS synthesis plan: each transcript parsed into (speaker, text, rate) turns,
with David (SAPI) assigned to Doctor and Zira to Patient, and speaking rate
varied by difficulty to act as a "speaking style" stress dimension.

Output: eval_data/corpus_audio/synthesis_plan.json
        eval_data/corpus_audio/selected_cases.json (full case data, for the pipeline run)
"""

import json
import re
from pathlib import Path

CORPUS_PATH = Path("eval_data/synthetic_clinical_corpus.json")
PLAN_PATH = Path("eval_data/corpus_audio/synthesis_plan.json")
SELECTED_PATH = Path("eval_data/corpus_audio/selected_cases.json")

RATE_BY_DIFFICULTY = {"easy": -2, "medium": 0, "hard": 2, "asr_stress": 3}


def parse_turns(transcript: str) -> list[tuple[str, str]]:
    """Split 'Doctor: ... Patient: ... Doctor: ...' into [(speaker, text), ...]."""
    parts = re.split(r"(Doctor:|Patient:)", transcript)
    parts = [p.strip() for p in parts if p.strip()]
    turns = []
    speaker = None
    for p in parts:
        if p in ("Doctor:", "Patient:"):
            speaker = p[:-1]
        elif speaker:
            turns.append((speaker, p))
    return turns


def select_cases(data: dict) -> list[dict]:
    by_category: dict[str, list[dict]] = {}
    for c in data["cases"]:
        by_category.setdefault(c["category"], []).append(c)

    selected = []
    for category, cases in by_category.items():
        by_diff = {"easy": [], "medium": [], "hard": []}
        for c in cases:
            by_diff[c["difficulty"]].append(c)
        # one easier case, one harder case per category (falls back gracefully
        # if a difficulty tier is empty for this category, e.g. no_medications has no hard)
        picks = []
        if by_diff["easy"]:
            picks.append(by_diff["easy"][0])
        elif by_diff["medium"]:
            picks.append(by_diff["medium"][0])
        if by_diff["hard"]:
            picks.append(by_diff["hard"][0])
        elif by_diff["medium"] and len(picks) < 2:
            picks.append(by_diff["medium"][min(1, len(by_diff["medium"]) - 1)])
        selected.extend(picks)

    asr_sample = data["asr_stress_cases"][::4][:5]  # every 4th, capped at 5
    selected.extend(asr_sample)
    return selected


def main() -> None:
    data = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    selected = select_cases(data)

    print(f"Selected {len(selected)} cases:")
    for c in selected:
        print(f"  {c['case_id']:35} ({c['category']}, {c['difficulty']})")

    plan = []
    for c in selected:
        turns = parse_turns(c["transcript"])
        rate = RATE_BY_DIFFICULTY[c["difficulty"]]
        plan.append({
            "case_id": c["case_id"],
            "rate": rate,
            "turns": [{"speaker": s, "text": t, "voice": "David" if s == "Doctor" else "Zira"} for s, t in turns],
        })

    PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLAN_PATH.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    SELECTED_PATH.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSynthesis plan -> {PLAN_PATH}")
    print(f"Selected case data -> {SELECTED_PATH}")


if __name__ == "__main__":
    main()
