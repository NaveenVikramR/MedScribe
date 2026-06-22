"""
Aggregates eval_data/corpus_pipeline_results.json into a stage-by-stage
failure analysis: how many expected items were lost at each stage
(Whisper corruption, Correction failure, Structuring failure, Generation
failure), overall and broken down by category/difficulty.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

RESULTS_PATH = Path("eval_data/corpus_pipeline_results.json")
SEP = "=" * 72


def classify(outcome: str) -> dict:
    whisper_corrupted = outcome.startswith("corrected_then") or outcome == "correction_failed"
    correction_recovered = outcome.startswith("corrected_then")
    correction_regressed = outcome == "whisper_ok_correction_dropped_it"
    structuring_failed = outcome.endswith("_structuring_failed")
    generation_failed = outcome.endswith("_generation_failed")
    fully_successful = outcome.endswith("_soap_ok")
    return {
        "whisper_corrupted": whisper_corrupted,
        "correction_recovered": correction_recovered,
        "correction_regressed": correction_regressed,
        "correction_failed_to_recover": outcome == "correction_failed",
        "structuring_failed": structuring_failed,
        "generation_failed": generation_failed,
        "fully_successful": fully_successful,
    }


def main() -> None:
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    valid = [r for r in results if "error" not in r]
    errored = [r for r in results if "error" in r]

    print(f"{SEP}\nSTAGE-BY-STAGE FAILURE ANALYSIS\n{SEP}")
    print(f"Cases processed: {len(valid)}  |  Cases errored: {len(errored)}")
    for r in errored:
        print(f"  ERROR: {r['case_id']} — {r.get('error')}")

    all_items = [(r, item) for r in valid for item in r["item_results"]]
    print(f"Total expected items tracked: {len(all_items)}\n")

    counts = Counter()
    for _, item in all_items:
        cls = classify(item["outcome"])
        for k, v in cls.items():
            if v:
                counts[k] += 1

    total = len(all_items)
    print("OVERALL STAGE OUTCOMES")
    print(f"  Whisper corruption rate          : {counts['whisper_corrupted']}/{total} ({counts['whisper_corrupted']/total:.1%})")
    print(f"    -> recovered by correction      : {counts['correction_recovered']}/{counts['whisper_corrupted'] or 1} "
          f"({counts['correction_recovered']/(counts['whisper_corrupted'] or 1):.1%} of corrupted)")
    print(f"    -> NOT recovered (correction_failed): {counts['correction_failed_to_recover']}/{counts['whisper_corrupted'] or 1}")
    print(f"  Correction regressions (was ok, correction broke it): {counts['correction_regressed']}")
    print(f"  Structuring failures (lost after correction succeeded): {counts['structuring_failed']}")
    print(f"  Generation failures (extracted but dropped from SOAP text): {counts['generation_failed']}")
    print(f"  Fully successful end-to-end       : {counts['fully_successful']}/{total} ({counts['fully_successful']/total:.1%})")

    print(f"\n{SEP}\nBREAKDOWN BY DIFFICULTY\n{SEP}")
    by_diff = defaultdict(list)
    for r, item in all_items:
        by_diff[r["difficulty"]].append(item)
    for diff, items in by_diff.items():
        n = len(items)
        success = sum(1 for i in items if classify(i["outcome"])["fully_successful"])
        corrupted = sum(1 for i in items if classify(i["outcome"])["whisper_corrupted"])
        print(f"  {diff:12} n={n:3}  fully_successful={success}/{n} ({success/n:.1%})  whisper_corrupted={corrupted}/{n} ({corrupted/n:.1%})")

    print(f"\n{SEP}\nBREAKDOWN BY CATEGORY\n{SEP}")
    by_cat = defaultdict(list)
    for r, item in all_items:
        by_cat[r["category"]].append(item)
    for cat, items in by_cat.items():
        n = len(items)
        success = sum(1 for i in items if classify(i["outcome"])["fully_successful"])
        print(f"  {cat:25} n={n:3}  fully_successful={success}/{n} ({success/n:.1%})")

    print(f"\n{SEP}\nDETAILED FAILURE LIST (non-successful items)\n{SEP}")
    for r, item in all_items:
        cls = classify(item["outcome"])
        if not cls["fully_successful"]:
            print(f"  [{r['case_id']:35}] [{item['section']:11}] {item['name']!r:30} -> {item['outcome']}")

    print(SEP)


if __name__ == "__main__":
    main()
