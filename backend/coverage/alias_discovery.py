"""
Task C — Alias discovery.

Finds terms that consistently retrieve the SAME canonical concept, but only
at weak similarity, across multiple occurrences. That consistency is the
signal: random noise wouldn't keep landing on the same canonical entry, but a
real missing alias (a spelling variant, abbreviation, or ASR-error pattern)
would. Example: "atorva statin" repeatedly resolving to "Atorvastatin" at
~0.55-0.79 similarity is exactly the alias that the Phase 1.1 alias system
was built to catch — this tool finds the *next* ones automatically.
"""

from collections import defaultdict
from typing import Callable

from backend.coverage.models import AliasSuggestion

WEAK_FLOOR = 0.55
WEAK_CEILING = 0.90

LookupIdFn = Callable[[str], "str | None"]


def _default_lookup_canonical_id(term: str) -> str | None:
    from backend.rag.db import db_cursor

    with db_cursor() as cur:
        cur.execute("SELECT id FROM medical_terms WHERE LOWER(term) = LOWER(%s) LIMIT 1;", (term,))
        row = cur.fetchone()
    return row[0] if row else None


def discover_alias_candidates(
    rows: list,
    min_evidence: int = 2,
    floor: float = WEAK_FLOOR,
    ceiling: float = WEAK_CEILING,
    _lookup_id_fn: LookupIdFn | None = None,
) -> list[AliasSuggestion]:
    lookup_id_fn = _lookup_id_fn or _default_lookup_canonical_id

    weak = [
        r for r in rows
        if r["retrieved_candidate"] and r["score"] is not None and floor <= r["score"] < ceiling
    ]

    grouped: dict[tuple[str, str], list] = defaultdict(list)
    for r in weak:
        key = (r["normalized_term"] or r["raw_term"], r["retrieved_candidate"])
        grouped[key].append(r)

    suggestions = []
    for (term, canonical_term), group in grouped.items():
        if len(group) < min_evidence:
            continue
        avg_sim = sum(r["score"] for r in group) / len(group)
        try:
            canonical_id = lookup_id_fn(canonical_term)
        except Exception:
            canonical_id = None
        suggestions.append(
            AliasSuggestion(
                suggested_alias=term,
                canonical_term=canonical_term,
                canonical_id=canonical_id,
                supporting_evidence_count=len(group),
                avg_similarity=avg_sim,
            )
        )

    suggestions.sort(key=lambda s: s.supporting_evidence_count, reverse=True)
    return suggestions
