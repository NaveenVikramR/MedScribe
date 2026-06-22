"""
PostgreSQL connection management, pgvector initialization, and schema creation.
"""

import logging
import os
from contextlib import contextmanager
from typing import Generator

import psycopg2
import psycopg2.extensions
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)

VECTOR_DIM = 384  # all-MiniLM-L6-v2 output dimension


def _build_dsn() -> str:
    return (
        f"host={os.getenv('PGHOST', 'localhost')} "
        f"port={os.getenv('PGPORT', '5432')} "
        f"dbname={os.getenv('PGDATABASE', 'medical_transcribe')} "
        f"user={os.getenv('PGUSER', 'postgres')} "
        f"password={os.getenv('PGPASSWORD', '')}"
    )


def get_connection() -> psycopg2.extensions.connection:
    try:
        conn = psycopg2.connect(_build_dsn())
        conn.autocommit = False
        return conn
    except psycopg2.OperationalError as exc:
        log.error("Failed to connect to PostgreSQL: %s", exc)
        raise


@contextmanager
def db_cursor(commit: bool = False) -> Generator[psycopg2.extensions.cursor, None, None]:
    """Yield a cursor; optionally commit on exit, always close the connection."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            yield cur
            if commit:
                conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Enable pgvector extension and create the medical_terms table + HNSW index."""
    log.info("Initializing database schema…")
    with db_cursor(commit=True) as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS medical_terms (
                id        VARCHAR PRIMARY KEY,
                term      TEXT    NOT NULL,
                category  TEXT    NOT NULL,
                embedding vector({VECTOR_DIM})
            );
        """)

        # HNSW index: best recall/speed trade-off for ~7k records
        cur.execute("""
            CREATE INDEX IF NOT EXISTS medical_terms_embedding_hnsw_idx
            ON medical_terms
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64);
        """)

        # B-tree index on category for filtered queries
        cur.execute("""
            CREATE INDEX IF NOT EXISTS medical_terms_category_idx
            ON medical_terms (category);
        """)

        # Alias table: alternate lookup forms (salt-stripped, whitespace-normalized,
        # combination-ingredient) that resolve back to their canonical medical_terms
        # row. Purely additive — medical_terms.term/embedding are never modified.
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS medical_term_aliases (
                alias_id        SERIAL PRIMARY KEY,
                medical_term_id VARCHAR NOT NULL REFERENCES medical_terms(id) ON DELETE CASCADE,
                alias_term      TEXT    NOT NULL,
                alias_type      TEXT    NOT NULL,
                embedding       vector({VECTOR_DIM}) NOT NULL,
                UNIQUE (medical_term_id, alias_term, alias_type)
            );
        """)

        cur.execute("""
            CREATE INDEX IF NOT EXISTS medical_term_aliases_embedding_hnsw_idx
            ON medical_term_aliases
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64);
        """)

        cur.execute("""
            CREATE INDEX IF NOT EXISTS medical_term_aliases_medical_term_id_idx
            ON medical_term_aliases (medical_term_id);
        """)

    log.info(
        "Schema ready: medical_terms table + HNSW index (dim=%d, metric=cosine).",
        VECTOR_DIM,
    )


def vec_to_pg(embedding: list[float]) -> str:
    """Serialize a float list to PostgreSQL vector literal: '[0.1,0.2,…]'"""
    return "[" + ",".join(str(v) for v in embedding) + "]"
