"""
ARCHIVED — one-time data patch, already applied to the live database/eval data. Not meant to be re-run; kept for provenance. Relative paths assume the old repo-root layout.

Targeted, evidence-verified patch for a confirmed dictionary gap found while
investigating residual allergen failures in the 25-case benchmark: "NSAID"
exists in the dictionary ONLY as a Disease-category entry (DIS03482, plus
DIS03467 "Nonsteroidal Anti-inflammatory Drugs and Ulcers") — there was no
Medication-category entry or alias at all. Patients commonly report "NSAIDs"
as a medication allergy, so allergy-context correction had no properly
categorized candidate to match against (confirmed via direct retrieval:
top-5 candidates for "NSA IDS" never surfaced any Medication-category hit
above sim=0.44).

This adds a new canonical Medication-category term (MED01096 = "NSAID"),
already appended to finaldata/medical_knowledge.json as the source of
truth, plus an alias for the common ASR fragmentation "NSA IDS".
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from dotenv import load_dotenv
load_dotenv()
import logging
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

from backend.rag.db import db_cursor, vec_to_pg
from backend.rag.embed import embed_batch

NEW_TERM_ID = "MED01096"
NEW_TERM = "NSAID"
NEW_CATEGORY = "Medication"
ALIASES = ["NSAIDs", "NSA IDS"]


def main() -> None:
    texts = [NEW_TERM] + ALIASES
    embeddings = embed_batch(texts, batch_size=8)
    term_emb, alias_embs = embeddings[0], embeddings[1:]

    with db_cursor(commit=True) as cur:
        cur.execute(
            """
            INSERT INTO medical_terms (id, term, category, embedding)
            VALUES (%s, %s, %s, %s::vector)
            ON CONFLICT (id) DO UPDATE
                SET term = EXCLUDED.term, category = EXCLUDED.category, embedding = EXCLUDED.embedding;
            """,
            (NEW_TERM_ID, NEW_TERM, NEW_CATEGORY, vec_to_pg(term_emb)),
        )
        for alias_term, emb in zip(ALIASES, alias_embs):
            cur.execute(
                """
                INSERT INTO medical_term_aliases (medical_term_id, alias_term, alias_type, embedding)
                VALUES (%s, %s, %s, %s::vector)
                ON CONFLICT (medical_term_id, alias_term, alias_type) DO UPDATE
                    SET embedding = EXCLUDED.embedding;
                """,
                (NEW_TERM_ID, alias_term, "normalized", vec_to_pg(emb)),
            )

    print(f"Inserted {NEW_TERM_ID} = {NEW_TERM!r} ({NEW_CATEGORY}) + {len(ALIASES)} alias(es).")


if __name__ == "__main__":
    main()
