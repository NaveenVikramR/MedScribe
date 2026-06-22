"""
CLI entrypoint tying all 6 Clinical Validation phases together.

Run:
    python -m backend.validation.run_validation_cli --build-packages
    python -m backend.validation.run_validation_cli --dashboard
    python -m backend.validation.run_validation_cli --queue
"""

import argparse
import sys

from dotenv import load_dotenv

load_dotenv()

SEP = "=" * 72


def main() -> int:
    parser = argparse.ArgumentParser(description="Clinical Validation phase CLI")
    parser.add_argument("--build-packages", action="store_true", dest="build_packages",
                         help="Build and export ReviewPackages from current audit logs")
    parser.add_argument("--dashboard", action="store_true", help="Print the validation dashboard")
    parser.add_argument("--queue", action="store_true", help="Print the prioritized review queue")
    parser.add_argument("--metrics", action="store_true", help="Print all Phase 3 metrics")
    args = parser.parse_args()

    if not any([args.build_packages, args.dashboard, args.queue, args.metrics]):
        args.build_packages = args.dashboard = args.queue = args.metrics = True

    if args.build_packages:
        from backend.validation.export import export_csv_summary, save_all_review_packages
        from backend.validation.package_builder import build_all_review_packages

        print(f"\n{SEP}\nPHASE 1 — BUILDING REVIEW PACKAGES\n{SEP}")
        packages = build_all_review_packages()
        paths = save_all_review_packages(packages)
        csv_path = export_csv_summary(packages)
        print(f"Built {len(packages)} review package(s).")
        print(f"JSON files: {len(paths)} -> eval_data/review_packages/")
        print(f"CSV summary -> {csv_path}")

    if args.queue:
        from backend.validation.export import load_all_review_packages
        from backend.validation.priority import build_review_queue

        print(f"\n{SEP}\nPHASE 5 — PRIORITIZED REVIEW QUEUE\n{SEP}")
        packages = load_all_review_packages()
        queue = build_review_queue(packages)
        for p in queue:
            print(f"  score={p.priority_score:3}  {p.case_id:35} flags={p.priority_flags}")

    if args.metrics:
        from backend.validation.export import load_all_review_packages
        from backend.validation.metrics import (
            compute_clinical_metrics,
            compute_correction_metrics,
            compute_entity_level_metrics,
            compute_operational_metrics,
            compute_soap_metrics,
        )
        from backend.validation.review_store import fetch_all_reviews

        print(f"\n{SEP}\nPHASE 3 — VALIDATION METRICS\n{SEP}")
        reviews = fetch_all_reviews()
        packages = {p.case_id: p for p in load_all_review_packages()}

        if len(reviews) < 30:
            print(f"*** WARNING: only {len(reviews)} human review(s) recorded. Metrics below")
            print(f"*** are a tooling smoke test, not a reliable clinical finding. ***\n")

        cm = compute_correction_metrics(reviews)
        print(f"correction_acceptance_rate  {cm.correction_acceptance_rate:.3f}")
        print(f"correction_edit_rate        {cm.correction_edit_rate:.3f}")

        sm = compute_soap_metrics(reviews)
        print(f"\nsoap_acceptance_rate        {sm.soap_acceptance_rate:.3f}")
        print(f"soap_minor_edit_rate        {sm.soap_minor_edit_rate:.3f}")
        print(f"soap_major_edit_rate        {sm.soap_major_edit_rate:.3f}")
        print(f"soap_rejection_rate         {sm.soap_rejection_rate:.3f}")

        clm = compute_clinical_metrics(reviews)
        print(f"\nmedication_accuracy         {clm.medication_accuracy:.3f}")
        print(f"condition_accuracy          {clm.condition_accuracy:.3f}")
        print(f"allergy_accuracy            {clm.allergy_accuracy:.3f}")
        print(f"plan_accuracy               {clm.plan_accuracy:.3f}")

        print(f"\nEntity-level precision/recall (where ground truth exists):")
        entity_metrics = compute_entity_level_metrics(reviews, packages)
        for section, em in entity_metrics.items():
            print(f"  {section:15} precision={em.precision:.3f}  recall={em.recall:.3f}  "
                  f"(tp={em.true_positives}, fp={em.false_positives}, fn={em.false_negatives})")

        om = compute_operational_metrics(reviews)
        print(f"\naverage_review_time         {om.average_review_time:.1f}s")
        print(f"average_edits_per_note      {om.average_edits_per_note:.2f}")

    if args.dashboard:
        from backend.validation.dashboard import print_dashboard
        from backend.validation.review_store import fetch_all_reviews

        print_dashboard(fetch_all_reviews())

    return 0


if __name__ == "__main__":
    sys.exit(main())
