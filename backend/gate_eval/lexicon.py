"""
In-memory view of the committed medical dictionary (etl/output/medical_knowledge.json)
plus the alias forms the production ingest generates (backend.rag.aliasing).

No database, no embeddings: this is what label validation and the local
(offline) retrieval backend are built on, so both can run anywhere.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from backend.rag.aliasing import generate_aliases

REPO_ROOT = Path(__file__).resolve().parents[2]
DICTIONARY_PATH = REPO_ROOT / "etl" / "output" / "medical_knowledge.json"
MANUAL_ALIASES_PATH = REPO_ROOT / "etl" / "output" / "manual_aliases.json"


def norm(text: str) -> str:
    """Comparison key: lowercase, hyphens -> spaces, collapse whitespace, strip edge punctuation."""
    text = text.lower().replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(".,;:!?\"'()")


@dataclass(frozen=True)
class Surface:
    """One searchable surface form that resolves to a canonical dictionary id."""
    text: str
    term_id: str
    canonical: str
    category: str
    kind: str  # "canonical" | "normalized" | "ingredient" | "brand_name" | "manual"


class Lexicon:
    def __init__(self, records: list[dict], manual_aliases: list[dict] | None = None):
        self.records = records
        self.by_id: dict[str, dict] = {r["id"]: r for r in records}
        self.surfaces: list[Surface] = []
        for r in records:
            self.surfaces.append(Surface(r["term"], r["id"], r["term"], r["category"], "canonical"))
            for alias, kind in generate_aliases(r["term"], r["category"]):
                self.surfaces.append(Surface(alias, r["id"], r["term"], r["category"], kind))
        for a in manual_aliases or []:
            rec = self.by_id.get(a["term_id"])
            if rec is None:
                raise ValueError(f"manual alias {a['alias']!r} points at unknown id {a['term_id']}")
            self.surfaces.append(Surface(a["alias"], rec["id"], rec["term"], rec["category"], a.get("kind", "manual")))

        self.by_norm: dict[str, list[Surface]] = {}
        for s in self.surfaces:
            self.by_norm.setdefault(norm(s.text), []).append(s)

    def exact(self, text: str) -> list[Surface]:
        """Every surface whose normalized text equals the normalized query."""
        return self.by_norm.get(norm(text), [])

    def exact_ids(self, text: str) -> set[str]:
        return {s.term_id for s in self.exact(text)}

    def term(self, term_id: str) -> str | None:
        rec = self.by_id.get(term_id)
        return rec["term"] if rec else None


def load_records(path: Path = DICTIONARY_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_manual_aliases(path: Path = MANUAL_ALIASES_PATH) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["aliases"]


@lru_cache(maxsize=2)
def get_lexicon(include_manual: bool = False) -> Lexicon:
    """The dictionary as evaluated. Manual aliases (etl/output/manual_aliases.json)
    are off by default: no published result used them."""
    return Lexicon(load_records(), load_manual_aliases() if include_manual else None)
