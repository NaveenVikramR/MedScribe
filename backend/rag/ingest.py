"""
Ingestion pipeline: load medical_knowledge.json → embed → batch upsert to PostgreSQL.

Run:
    python -m backend.rag.ingest
    python -m backend.rag.ingest --path etl/output/medical_knowledge.json --batch-size 128
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from psycopg2.extras import execute_batch

from backend.rag.aliasing import generate_aliases
from backend.rag.db import db_cursor, init_db, vec_to_pg
from backend.rag.embed import embed_batch

log = logging.getLogger(__name__)

DEFAULT_DATA_PATH = Path(__file__).parents[2] / "etl" / "output" / "medical_knowledge.json"
DEFAULT_BATCH_SIZE = 128


def load_knowledge(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a non-empty JSON array in the data file.")
    log.info("Loaded %d records from %s", len(data), path)
    return data


def ingest(path: Path = DEFAULT_DATA_PATH, batch_size: int = DEFAULT_BATCH_SIZE) -> None:
    t_start = time.perf_counter()

    init_db()

    records = load_knowledge(path)
    terms = [r["term"] for r in records]

    log.info("Generating embeddings for %d terms (batch_size=%d)…", len(terms), batch_size)
    t_embed = time.perf_counter()
    embeddings = embed_batch(terms, batch_size=batch_size)
    log.info("Embeddings generated in %.1fs", time.perf_counter() - t_embed)

    # Build rows: serialize embedding to pg vector literal
    rows = [
        (r["id"], r["term"], r["category"], vec_to_pg(emb))
        for r, emb in zip(records, embeddings)
    ]

    log.info("Upserting %d rows into PostgreSQL (page_size=%d)…", len(rows), batch_size)
    t_db = time.perf_counter()
    with db_cursor(commit=True) as cur:
        execute_batch(
            cur,
            """
            INSERT INTO medical_terms (id, term, category, embedding)
            VALUES (%s, %s, %s, %s::vector)
            ON CONFLICT (id) DO UPDATE
                SET term      = EXCLUDED.term,
                    category  = EXCLUDED.category,
                    embedding = EXCLUDED.embedding;
            """,
            rows,
            page_size=batch_size,
        )
    log.info("DB upsert completed in %.1fs", time.perf_counter() - t_db)

    ingest_aliases(records, batch_size=batch_size)

    log.info(
        "Ingestion complete: %d records in %.1fs total.",
        len(rows),
        time.perf_counter() - t_start,
    )


def ingest_aliases(records: list[dict[str, Any]], batch_size: int = DEFAULT_BATCH_SIZE) -> None:
    """
    Generate and upsert alternate lookup forms (salt-stripped, whitespace-
    normalized, combination-ingredient) for each record into
    medical_term_aliases. Additive and idempotent — never modifies
    medical_terms. Requires the parent rows to already exist (run after the
    main upsert).
    """
    t_start = time.perf_counter()

    pairs: list[tuple[str, str, str]] = []  # (medical_term_id, alias_term, alias_type)
    for r in records:
        for alias_term, alias_type in generate_aliases(r["term"], r["category"]):
            pairs.append((r["id"], alias_term, alias_type))

    if not pairs:
        log.info("No aliases generated.")
        return

    log.info("Generating embeddings for %d alias term(s)…", len(pairs))
    alias_texts = [p[1] for p in pairs]
    embeddings = embed_batch(alias_texts, batch_size=batch_size)

    rows = [
        (medical_term_id, alias_term, alias_type, vec_to_pg(emb))
        for (medical_term_id, alias_term, alias_type), emb in zip(pairs, embeddings)
    ]

    log.info("Upserting %d alias row(s) into medical_term_aliases…", len(rows))
    with db_cursor(commit=True) as cur:
        execute_batch(
            cur,
            """
            INSERT INTO medical_term_aliases
                (medical_term_id, alias_term, alias_type, embedding)
            VALUES (%s, %s, %s, %s::vector)
            ON CONFLICT (medical_term_id, alias_term, alias_type) DO UPDATE
                SET embedding = EXCLUDED.embedding;
            """,
            rows,
            page_size=batch_size,
        )

    log.info(
        "Alias ingestion complete: %d aliases in %.1fs.",
        len(rows),
        time.perf_counter() - t_start,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest medical knowledge into PostgreSQL + pgvector")
    parser.add_argument(
        "--path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to medical_knowledge.json",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        dest="batch_size",
        help="Embedding + DB batch size (default: 128)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s",
        level=logging.INFO,
        datefmt="%H:%M:%S",
    )
    args = _parse_args()
    try:
        ingest(path=args.path, batch_size=args.batch_size)
    except Exception as exc:
        log.error("Ingestion failed: %s", exc)
        sys.exit(1)
