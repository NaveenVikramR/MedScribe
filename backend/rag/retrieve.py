"""
Medical term retrieval via vector similarity search.

Core API:
    retrieve_medical_terms(query, top_k=5) -> list[MedicalMatch]
    term_exists_exact(term) -> MedicalMatch | None
    retrieve_by_category(query, category, top_k=5) -> list[MedicalMatch]
"""

import logging
from typing import Optional

from backend.rag.db import db_cursor, vec_to_pg
from backend.rag.embed import embed_text

log = logging.getLogger(__name__)


class MedicalMatch(dict):
    """
    Typed dict shape:
        id          : str   — original record ID (e.g. "MED00001")
        term        : str   — medical term
        category    : str   — "Medication" | "Disease" | "Treatment"
        similarity  : float — cosine similarity in [0, 1]; higher = more similar
        matched_via : str   — "canonical_name" | "alias" (which representation
                      produced this match's similarity score)
        replacement : str   — optional; text to write when it differs from
                      `term` (set for ingredient-alias matches)
    """


def term_exists_exact(term: str) -> Optional[MedicalMatch]:
    """
    Exact (case-insensitive) lookup against canonical terms and aliases —
    no embedding involved. Used for identity protection: if the raw text
    already IS some canonical term or alias verbatim, no correction is needed.

    Returns None if no exact match exists.
    """
    if not term.strip():
        return None

    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, term, category, 'canonical_name' AS matched_via
            FROM medical_terms
            WHERE LOWER(term) = LOWER(%s)

            UNION ALL

            SELECT mt.id, mt.term, mt.category, 'alias' AS matched_via
            FROM medical_term_aliases a
            JOIN medical_terms mt ON mt.id = a.medical_term_id
            WHERE LOWER(a.alias_term) = LOWER(%s)

            LIMIT 1;
            """,
            (term, term),
        )
        row = cur.fetchone()

    if row is None:
        return None

    return MedicalMatch(
        id=row[0], term=row[1], category=row[2], similarity=1.0, matched_via=row[3]
    )


def retrieve_medical_terms(
    query: str,
    top_k: int = 5,
    category: Optional[str] = None,
    use_aliases: bool = True,
) -> list[MedicalMatch]:
    """
    Embed query text and return the top_k most similar medical terms.

    Args:
        query:       Free-text clinical query (may contain typos / colloquial names).
        top_k:       Number of results to return.
        category:    Optional filter — "Medication", "Disease", or "Treatment".
        use_aliases: If True (default), also search medical_term_aliases
                     (salt-stripped, whitespace-normalized, and combination-
                     ingredient lookup forms) and merge results by canonical
                     term, keeping each term's best similarity score. Set
                     False to use the original single-table search (rollback
                     / A-B comparison).

    Returns:
        List of MedicalMatch dicts ordered by descending similarity.

    Raises:
        ValueError: if query is empty.
        psycopg2.Error: on database failure.
    """
    if not query.strip():
        raise ValueError("Query must not be empty.")
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    query_vec = vec_to_pg(embed_text(query))

    if not use_aliases:
        if category:
            sql = """
                SELECT id, term, category, 1 - (embedding <=> %s::vector) AS similarity,
                       'canonical_name' AS matched_via
                FROM  medical_terms
                WHERE category = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
            """
            params = (query_vec, category, query_vec, top_k)
        else:
            sql = """
                SELECT id, term, category, 1 - (embedding <=> %s::vector) AS similarity,
                       'canonical_name' AS matched_via
                FROM  medical_terms
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
            """
            params = (query_vec, query_vec, top_k)

        with db_cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
    else:
        # Each branch keeps its own ORDER BY + LIMIT so it can still use its
        # HNSW index. The ranked CTE then keeps, per canonical id, only the
        # single best-scoring representation (canonical or alias) — which is
        # what lets us report matched_via instead of just MAX(similarity).
        candidate_limit = top_k * 3

        if category:
            sql = """
                WITH candidates AS (
                    (
                        SELECT id, term, category, 1 - (embedding <=> %s::vector) AS similarity,
                               'canonical_name' AS matched_via, term AS surface, NULL::text AS alias_type
                        FROM medical_terms
                        WHERE category = %s
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                    )
                    UNION ALL
                    (
                        SELECT mt.id, mt.term, mt.category, 1 - (a.embedding <=> %s::vector) AS similarity,
                               'alias' AS matched_via, a.alias_term AS surface, a.alias_type
                        FROM medical_term_aliases a
                        JOIN medical_terms mt ON mt.id = a.medical_term_id
                        WHERE mt.category = %s
                        ORDER BY a.embedding <=> %s::vector
                        LIMIT %s
                    )
                ),
                ranked AS (
                    SELECT *, ROW_NUMBER() OVER (PARTITION BY id ORDER BY similarity DESC) AS rn
                    FROM candidates
                )
                SELECT id, term, category, similarity, matched_via, surface, alias_type
                FROM ranked
                WHERE rn = 1
                ORDER BY similarity DESC
                LIMIT %s;
            """
            params = (
                query_vec, category, query_vec, candidate_limit,
                query_vec, category, query_vec, candidate_limit,
                top_k,
            )
        else:
            sql = """
                WITH candidates AS (
                    (
                        SELECT id, term, category, 1 - (embedding <=> %s::vector) AS similarity,
                               'canonical_name' AS matched_via, term AS surface, NULL::text AS alias_type
                        FROM medical_terms
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                    )
                    UNION ALL
                    (
                        SELECT mt.id, mt.term, mt.category, 1 - (a.embedding <=> %s::vector) AS similarity,
                               'alias' AS matched_via, a.alias_term AS surface, a.alias_type
                        FROM medical_term_aliases a
                        JOIN medical_terms mt ON mt.id = a.medical_term_id
                        ORDER BY a.embedding <=> %s::vector
                        LIMIT %s
                    )
                ),
                ranked AS (
                    SELECT *, ROW_NUMBER() OVER (PARTITION BY id ORDER BY similarity DESC) AS rn
                    FROM candidates
                )
                SELECT id, term, category, similarity, matched_via, surface, alias_type
                FROM ranked
                WHERE rn = 1
                ORDER BY similarity DESC
                LIMIT %s;
            """
            params = (
                query_vec, query_vec, candidate_limit,
                query_vec, query_vec, candidate_limit,
                top_k,
            )

        with db_cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    results: list[MedicalMatch] = []
    for row in rows:
        m = MedicalMatch(
            id=row[0],
            term=row[1],
            category=row[2],
            similarity=round(float(row[3]), 4),
            matched_via=row[4],
        )
        # An ingredient alias resolves to a combination product; the text to
        # write is the ingredient, not the combination (docs/AUDIT.md, G4).
        if len(row) > 6 and row[6] == "ingredient":
            m["replacement"] = row[5]
        results.append(m)

    if results:
        log.info(
            "retrieve('%s', top_k=%d%s) -> top: '%s' [%s] sim=%.4f via=%s",
            query,
            top_k,
            f", category={category}" if category else "",
            results[0]["term"],
            results[0]["category"],
            results[0]["similarity"],
            results[0]["matched_via"],
        )
    else:
        log.warning("retrieve('%s') returned no results.", query)

    return results


def retrieve_medications(query: str, top_k: int = 5) -> list[MedicalMatch]:
    return retrieve_medical_terms(query, top_k=top_k, category="Medication")


def retrieve_diseases(query: str, top_k: int = 5) -> list[MedicalMatch]:
    return retrieve_medical_terms(query, top_k=top_k, category="Disease")


def retrieve_treatments(query: str, top_k: int = 5) -> list[MedicalMatch]:
    return retrieve_medical_terms(query, top_k=top_k, category="Treatment")
