"""
Phase 2 — Persistence for HumanReview records.

SQLite (not flat JSON files) so this scales unchanged from 7 cases to
500+ (Phase 6) — no workflow redesign needed as volume grows. Key scalar
fields get real columns for fast filtering/grouping; full nested detail
(edits/error items) is kept in a JSON blob column for fidelity.
"""

import datetime
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from backend.validation.models import CorrectionReview, HumanReview, SectionedEditItem, SoapReview

DEFAULT_DB_PATH = Path(__file__).parents[2] / "eval_data" / "human_reviews.sqlite3"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS human_reviews (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id                 TEXT NOT NULL,
    reviewer_id             TEXT,
    reviewed_at             TEXT NOT NULL,
    review_time_seconds     REAL,
    correction_edit_type    TEXT NOT NULL,
    soap_edit_type          TEXT NOT NULL,
    correction_review_json  TEXT NOT NULL,
    soap_review_json        TEXT NOT NULL
);
"""


def init_review_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(_SCHEMA)


def submit_review(review: HumanReview, db_path: Path = DEFAULT_DB_PATH) -> None:
    init_review_db(db_path)
    reviewed_at = review.reviewed_at or datetime.datetime.now(datetime.timezone.utc).isoformat()

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO human_reviews
                (case_id, reviewer_id, reviewed_at, review_time_seconds,
                 correction_edit_type, soap_edit_type,
                 correction_review_json, soap_review_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                review.case_id,
                review.reviewer_id,
                reviewed_at,
                review.review_time_seconds,
                review.correction_review.edit_type,
                review.soap_review.edit_type,
                json.dumps(asdict(review.correction_review)),
                json.dumps(asdict(review.soap_review)),
            ),
        )


def _row_to_review(row: sqlite3.Row) -> HumanReview:
    cr = json.loads(row["correction_review_json"])
    sr = json.loads(row["soap_review_json"])

    return HumanReview(
        case_id=row["case_id"],
        reviewer_id=row["reviewer_id"],
        reviewed_at=row["reviewed_at"],
        review_time_seconds=row["review_time_seconds"],
        correction_review=CorrectionReview(
            edit_type=cr["edit_type"], edits=cr.get("edits", []), notes=cr.get("notes", "")
        ),
        soap_review=SoapReview(
            edit_type=sr["edit_type"],
            major_errors=[SectionedEditItem(**i) for i in sr.get("major_errors", [])],
            minor_edits=[SectionedEditItem(**i) for i in sr.get("minor_edits", [])],
            missing_information=[SectionedEditItem(**i) for i in sr.get("missing_information", [])],
            hallucinated_information=[SectionedEditItem(**i) for i in sr.get("hallucinated_information", [])],
            review_notes=sr.get("review_notes", ""),
        ),
    )


def fetch_all_reviews(db_path: Path = DEFAULT_DB_PATH) -> list[HumanReview]:
    init_review_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM human_reviews ORDER BY id;").fetchall()
    return [_row_to_review(r) for r in rows]


def fetch_review_for_case(case_id: str, db_path: Path = DEFAULT_DB_PATH) -> HumanReview | None:
    init_review_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM human_reviews WHERE case_id = ? ORDER BY id DESC LIMIT 1;", (case_id,)
        ).fetchone()
    return _row_to_review(row) if row else None
