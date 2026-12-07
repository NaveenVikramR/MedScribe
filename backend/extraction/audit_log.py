"""
SQLite audit logging for the correction pipeline (production + A/B comparison).

Known limitation: candidates discarded by an extractor's own verbatim check
never reach this log (the same visibility gap already noted for
raw_term_fidelity_rate in backend.evaluation.runner) — every record logged
here has, by construction, already passed that check, so found_verbatim is
always True for entries that exist. A true verbatim-failure rate would
require instrumenting the extractors to report discards, not just successes.
"""

import datetime
import json
import os
import sqlite3
from pathlib import Path

from backend.correction.models import CandidateAudit
from backend.privacy.redaction import redact

DEFAULT_DB_PATH = Path(__file__).parents[2] / "eval_data" / "extraction_audit.sqlite3"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS extraction_audit_log (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp           TEXT NOT NULL,
    transcript_id       TEXT,
    transcript_text     TEXT,
    extractor           TEXT NOT NULL,
    action              TEXT NOT NULL,
    raw_term            TEXT NOT NULL,
    normalized_term     TEXT,
    found_verbatim      INTEGER NOT NULL,
    retrieved_candidate TEXT,
    matched_via         TEXT,
    score               REAL,
    accepted            INTEGER NOT NULL,
    review_required     INTEGER NOT NULL,
    identity_protected  INTEGER NOT NULL
);
"""

# Migration: columns added after the table's initial creation. Each entry is
# (column_name, column_ddl) — applied via ALTER TABLE if missing, so existing
# rows are preserved rather than dropped.
_MIGRATIONS = [
    ("transcript_text", "TEXT"),
    ("action", "TEXT NOT NULL DEFAULT 'unknown'"),
    ("margin", "REAL"),
    ("top1_score", "REAL"),
    ("top2_score", "REAL"),
    ("model", "TEXT"),
]


def init_audit_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(_SCHEMA)
        existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(extraction_audit_log);")}
        for col_name, col_ddl in _MIGRATIONS:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE extraction_audit_log ADD COLUMN {col_name} {col_ddl};")


def log_audit_entries(
    extractor_name: str,
    audit_log: list[CandidateAudit],
    *,
    transcript_id: str | None = None,
    transcript_text: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    init_audit_db(db_path)
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    # The full transcript is NOT stored unless explicitly enabled, and then
    # only in redacted form (docs/SAFETY.md). Extracted spans (raw_term) are
    # still stored: they are the audit trail.
    if transcript_text is not None:
        if os.getenv("MEDSCRIBE_AUDIT_STORE_TRANSCRIPT", "0").lower() in ("1", "true", "yes"):
            transcript_text = redact(transcript_text).text
        else:
            transcript_text = None

    rows = [
        (
            timestamp,
            transcript_id,
            transcript_text,
            extractor_name,
            a.action,
            a.raw_term,
            a.normalized_term,
            1,  # found_verbatim — always True for entries that reach this log
            a.matched_term,
            a.matched_via,
            a.similarity,
            1 if a.action == "corrected" else 0,
            1 if a.review_required else 0,
            1 if a.identity_protected else 0,
            a.margin,
            a.top1_score,
            a.top2_score,
            a.model,
        )
        for a in audit_log
    ]

    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO extraction_audit_log
                (timestamp, transcript_id, transcript_text, extractor, action,
                 raw_term, normalized_term, found_verbatim, retrieved_candidate,
                 matched_via, score, accepted, review_required, identity_protected,
                 margin, top1_score, top2_score, model)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows,
        )


def entry_as_json(
    extractor_name: str,
    audit: CandidateAudit,
) -> str:
    """Render one audit entry as JSON, per the expanded Phase 3 schema."""
    return json.dumps(
        {
            "extractor": extractor_name,
            "raw_term": audit.raw_term,
            "normalized_term": audit.normalized_term,
            "found_verbatim": True,
            "retrieved_candidate": audit.matched_term,
            "matched_via": audit.matched_via,
            "score": audit.similarity,
            "accepted": audit.action == "corrected",
            "review_required": audit.review_required,
            "identity_protected": audit.identity_protected,
            "model": audit.model,
        }
    )


def fetch_all(db_path: Path = DEFAULT_DB_PATH) -> list[sqlite3.Row]:
    init_audit_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute("SELECT * FROM extraction_audit_log ORDER BY id;").fetchall()
