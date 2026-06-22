"""
CLI entrypoint: run the full coverage analysis / active-learning suite
against the production audit log.

Run:
    python -m backend.coverage.run_coverage_report
    python -m backend.coverage.run_coverage_report --generate-drafts
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

SEP = "=" * 72


def main() -> int:
    parser = argparse.ArgumentParser(description="Coverage analysis over the production audit log")
    parser.add_argument("--generate-drafts", action="store_true", dest="generate_drafts",
                         help="Also generate draft eval cases for human review")
    parser.add_argument("--drafts-limit", type=int, default=100, dest="drafts_limit")
    args = parser.parse_args()

    from backend.coverage.alias_discovery import discover_alias_candidates
    from backend.coverage.analysis import (
        get_low_confidence_retrievals,
        get_review_required_terms,
        get_unmatched_terms,
    )
    from backend.coverage.dashboard import print_dashboard
    from backend.coverage.dictionary_expansion import build_expansion_report
    from backend.coverage.eval_growth import generate_draft_eval_cases, save_draft_cases
    from backend.coverage.metrics import compute_coverage_metrics, save_metrics_snapshot
    from backend.extraction.audit_log import DEFAULT_DB_PATH, fetch_all

    rows = fetch_all(DEFAULT_DB_PATH)
    print(f"Loaded {len(rows)} audit log rows from {DEFAULT_DB_PATH}")

    # Task A
    print(f"\n{SEP}\nTASK A — UNMATCHED EXTRACTED TERMS (ranked by frequency)\n{SEP}")
    for s in get_unmatched_terms(rows)[:20]:
        print(f"  {s.occurrence_count:4}x  {s.normalized_term:<30} "
              f"best_seen={s.best_candidate_seen!r} sim={s.best_similarity_seen:.3f}")

    print(f"\n{SEP}\nTASK A — REVIEW_REQUIRED TERMS (ranked by frequency)\n{SEP}")
    for s in get_review_required_terms(rows)[:20]:
        print(f"  {s.occurrence_count:4}x  {s.raw_term:<30} "
              f"avg_score={s.avg_score:.3f} common_candidate={s.most_common_candidate!r}")

    print(f"\n{SEP}\nTASK A — LOW-CONFIDENCE RETRIEVALS (ranked by frequency)\n{SEP}")
    for s in get_low_confidence_retrievals(rows)[:20]:
        print(f"  {s.occurrence_count:4}x  {s.normalized_term:<30} "
              f"best_seen={s.best_candidate_seen!r} sim={s.best_similarity_seen:.3f}")

    # Task B
    print(f"\n{SEP}\nTASK B — DICTIONARY EXPANSION CANDIDATES\n{SEP}")
    expansion = build_expansion_report(rows)
    for bucket_name, candidates in expansion.items():
        print(f"\n{bucket_name} ({len(candidates)}):")
        for c in candidates[:10]:
            print(f"  {c.extracted_term!r:25} (norm={c.normalized_term!r}, "
                  f"count={c.occurrence_count}, top_candidates={c.top_candidates})")

    # Task C
    print(f"\n{SEP}\nTASK C — SUGGESTED ALIASES\n{SEP}")
    for a in discover_alias_candidates(rows)[:20]:
        print(f"  {a.suggested_alias!r:25} -> {a.canonical_term!r:30} "
              f"(id={a.canonical_id}, evidence={a.supporting_evidence_count}, "
              f"avg_sim={a.avg_similarity:.3f})")

    # Task E
    print(f"\n{SEP}\nTASK E — COVERAGE METRICS\n{SEP}")
    metrics = compute_coverage_metrics(rows)
    print(f"  total_candidates        {metrics.total_candidates}")
    print(f"  dictionary_hit_rate     {metrics.dictionary_hit_rate:.3f}")
    print(f"  alias_hit_rate          {metrics.alias_hit_rate:.3f}")
    print(f"  review_required_rate    {metrics.review_required_rate:.3f}")
    print(f"  coverage_gap_rate       {metrics.coverage_gap_rate:.3f}")
    save_metrics_snapshot(metrics)
    print(f"  (snapshot appended to coverage_metrics_history.jsonl)")

    # Task D
    if args.generate_drafts:
        print(f"\n{SEP}\nTASK D — DRAFT EVAL CASES (NEEDS HUMAN REVIEW)\n{SEP}")
        drafts = generate_draft_eval_cases(rows, limit=args.drafts_limit)
        drafts_path = Path("eval_data/draft_eval_cases.json")
        save_draft_cases(drafts, drafts_path)
        print(f"  Generated {len(drafts)} draft case(s) -> {drafts_path}")
        print(f"  NONE of these are ground truth — each needs human confirmation")
        print(f"  before promotion into eval_data/seed_dataset.json.")

    # Task F
    print_dashboard(rows)

    return 0


if __name__ == "__main__":
    sys.exit(main())
