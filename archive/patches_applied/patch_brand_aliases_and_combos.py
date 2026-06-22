"""
ARCHIVED — one-time data patch, already applied to the live database/eval data. Not meant to be re-run; kept for provenance. Relative paths assume the old repo-root layout.

Targeted, evidence-based patches confirmed by direct verification (not
guessed): adds the Sitagliptin ingredient alias the combo-splitter missed
(no conjunction word in "Sitagliptin Metformin HCL") and brand-name aliases
for Prozac/Inderal/Zyrtec, whose generics were confirmed to exist cleanly
in the dictionary but with no brand-name link.
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from dotenv import load_dotenv
load_dotenv()
import logging
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

from backend.rag.db import db_cursor, vec_to_pg
from backend.rag.embed import embed_batch
from backend.rag.retrieve import term_exists_exact, retrieve_medical_terms

# (alias_term, generic_search_term) — generic_search_term used to find the
# canonical_id to attach the brand alias to.
BRAND_PATCHES = [
    ("Prozac", "fluoxetine"),
    ("Inderal", "propranolol"),
    ("Zyrtec", "cetirizine"),
]

# Sitagliptin Metformin HCL (MED00824) — confirmed via verify_remaining_gaps.py:
# no conjunction word, so split_combination_ingredients() never split it.
COMBO_PATCHES = [
    ("MED00824", "Sitagliptin", "ingredient"),
]


def resolve_generic_id(name: str) -> str | None:
    exact = term_exists_exact(name)
    if exact:
        return exact["id"]
    candidates = retrieve_medical_terms(name, top_k=1)
    if candidates and candidates[0]["similarity"] >= 0.95:
        return candidates[0]["id"]
    return None


def main() -> None:
    rows_to_insert = []

    print("--- Resolving brand-name targets ---")
    for brand, generic in BRAND_PATCHES:
        canonical_id = resolve_generic_id(generic)
        if canonical_id is None:
            print(f"  SKIP {brand!r} -> {generic!r}: no confident generic match found")
            continue
        print(f"  {brand!r} -> {generic!r} -> {canonical_id}")
        rows_to_insert.append((canonical_id, brand, "brand_name"))

    for canonical_id, alias_term, alias_type in COMBO_PATCHES:
        print(f"  {alias_term!r} -> {canonical_id} (type={alias_type})")
        rows_to_insert.append((canonical_id, alias_term, alias_type))

    if not rows_to_insert:
        print("\nNothing to insert.")
        return

    print(f"\n--- Embedding {len(rows_to_insert)} alias term(s) ---")
    texts = [r[1] for r in rows_to_insert]
    embeddings = embed_batch(texts, batch_size=8)

    with db_cursor(commit=True) as cur:
        for (canonical_id, alias_term, alias_type), emb in zip(rows_to_insert, embeddings):
            cur.execute(
                """
                INSERT INTO medical_term_aliases (medical_term_id, alias_term, alias_type, embedding)
                VALUES (%s, %s, %s, %s::vector)
                ON CONFLICT (medical_term_id, alias_term, alias_type) DO UPDATE
                    SET embedding = EXCLUDED.embedding;
                """,
                (canonical_id, alias_term, alias_type, vec_to_pg(emb)),
            )

    print(f"\nInserted/updated {len(rows_to_insert)} alias row(s).")


if __name__ == "__main__":
    main()
