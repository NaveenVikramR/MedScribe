"""
SQLite audit logging for the SOAP generation stage — sibling table to
backend.extraction.audit_log, joined by transcript_id.

This is what makes review packages "reproducible from audit logs": the
ReviewPackage builder reads correction rows from extraction_audit_log and
SOAP rows from here, purely reconstructing a package from already-persisted
JSON — no new LLM calls needed.
"""

import datetime
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from backend.soap.models import ClinicalStructure, SOAPNote

DEFAULT_DB_PATH = Path(__file__).parents[2] / "eval_data" / "soap_audit_log.sqlite3"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS soap_audit_log (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp         TEXT NOT NULL,
    transcript_id     TEXT NOT NULL UNIQUE,
    structured_output TEXT NOT NULL,
    soap_note         TEXT NOT NULL
);
"""

# Migration: flat columns for fast querying without parsing the JSON blobs —
# same pattern as backend.validation.review_store.
_MIGRATIONS = [
    ("structurer_model", "TEXT"),
    ("generator_model", "TEXT"),
]


def init_soap_audit_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(_SCHEMA)
        existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(soap_audit_log);")}
        for col_name, col_ddl in _MIGRATIONS:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE soap_audit_log ADD COLUMN {col_name} {col_ddl};")


def log_soap_output(
    transcript_id: str,
    structure: ClinicalStructure,
    note: SOAPNote,
    *,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    init_soap_audit_db(db_path)
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

    structured_json = json.dumps(asdict(structure))
    note_json = json.dumps(
        {
            "subjective": note.subjective,
            "objective": note.objective,
            "assessment": note.assessment,
            "plan": note.plan,
            "generator_model": note.generator_model,
        }
    )

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO soap_audit_log
                (timestamp, transcript_id, structured_output, soap_note,
                 structurer_model, generator_model)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(transcript_id) DO UPDATE SET
                timestamp = excluded.timestamp,
                structured_output = excluded.structured_output,
                soap_note = excluded.soap_note,
                structurer_model = excluded.structurer_model,
                generator_model = excluded.generator_model;
            """,
            (timestamp, transcript_id, structured_json, note_json,
             structure.model, note.generator_model),
        )


def fetch_soap_entry(transcript_id: str, db_path: Path = DEFAULT_DB_PATH) -> dict | None:
    init_soap_audit_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM soap_audit_log WHERE transcript_id = ?;", (transcript_id,)
        ).fetchone()
    if row is None:
        return None
    return {
        "transcript_id": row["transcript_id"],
        "timestamp": row["timestamp"],
        "structured_output": json.loads(row["structured_output"]),
        "soap_note": json.loads(row["soap_note"]),
        "structurer_model": row["structurer_model"],
        "generator_model": row["generator_model"],
    }


def fetch_all_soap_entries(db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    init_soap_audit_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM soap_audit_log ORDER BY id;").fetchall()
    return [
        {
            "transcript_id": r["transcript_id"],
            "timestamp": r["timestamp"],
            "structured_output": json.loads(r["structured_output"]),
            "soap_note": json.loads(r["soap_note"]),
            "structurer_model": r["structurer_model"],
            "generator_model": r["generator_model"],
        }
        for r in rows
    ]
