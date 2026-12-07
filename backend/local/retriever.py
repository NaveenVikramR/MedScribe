"""
Offline retriever: character-trigram TF-IDF cosine over the committed
dictionary and its generated aliases. Deterministic, no network, no database,
no model weights.

It returns the same MedicalMatch shape as backend.rag.retrieve, so the
correction engine and gate run unchanged on top of it. Its similarity scale is
NOT the MiniLM cosine scale used in production: thresholds tuned on one do
not transfer to the other.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from backend.gate_eval.lexicon import Lexicon, Surface, get_lexicon
from backend.rag.match import MedicalMatch

_KEY_RE = re.compile(r"[^a-z0-9]")


def _key(text: str) -> str:
    return _KEY_RE.sub("", text.lower())


def _grams(text: str) -> Counter:
    k = f"^{_key(text)}$"
    return Counter(k[i:i + 3] for i in range(len(k) - 2))


class TrigramIndex:
    def __init__(self, lex: Lexicon):
        self.lex = lex
        self.surfaces: list[Surface] = lex.surfaces
        grams = [_grams(s.text) for s in self.surfaces]
        df: Counter = Counter()
        for g in grams:
            df.update(g.keys())
        n = len(self.surfaces)
        self.idf = {g: math.log(1 + n / c) for g, c in df.items()}
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, g in enumerate(grams):
            w = {t: c * self.idf[t] for t, c in g.items()}
            norm = math.sqrt(sum(v * v for v in w.values())) or 1.0
            for t, v in w.items():
                self.postings[t].append((i, v / norm))

    def search(self, query: str, top_k: int = 3, category: str | None = None) -> list[MedicalMatch]:
        if not query.strip():
            raise ValueError("Query must not be empty.")
        q = _grams(query)
        w = {t: c * self.idf.get(t, math.log(1 + len(self.surfaces))) for t, c in q.items()}
        qn = math.sqrt(sum(v * v for v in w.values())) or 1.0
        scores: dict[int, float] = defaultdict(float)
        for t, v in w.items():
            for i, sv in self.postings.get(t, ()):
                scores[i] += (v / qn) * sv

        # Keep each canonical id's best surface, like the production alias merge.
        best: dict[str, tuple[float, Surface]] = {}
        for i, sc in scores.items():
            s = self.surfaces[i]
            if category and s.category != category:
                continue
            prev = best.get(s.term_id)
            if prev is None or sc > prev[0] + 1e-12 or (abs(sc - prev[0]) <= 1e-12 and s.kind == "canonical"):
                best[s.term_id] = (sc, s)
        ranked = sorted(best.values(), key=lambda x: (-x[0], x[1].term_id))[:top_k]
        out = []
        for sc, s in ranked:
            m = MedicalMatch(
                id=s.term_id, term=s.canonical, category=s.category,
                similarity=round(min(sc, 1.0), 4),
                matched_via="canonical_name" if s.kind == "canonical" else "alias",
            )
            if s.kind == "ingredient":
                m["replacement"] = s.text
            out.append(m)
        return out


@lru_cache(maxsize=1)
def get_index() -> TrigramIndex:
    return TrigramIndex(get_lexicon(include_manual=False))


def retrieve(query: str, top_k: int, category: str | None) -> list[MedicalMatch]:
    """Same contract as backend.correction.service._default_retrieve: category is a soft hint."""
    idx = get_index()
    if category:
        res = idx.search(query, top_k=top_k, category=category)
        if res:
            return res
    return idx.search(query, top_k=top_k)


def term_exists_exact(term: str) -> MedicalMatch | None:
    """Same contract as backend.rag.retrieve.term_exists_exact."""
    hits = get_lexicon(include_manual=False).exact(term)
    if not hits:
        return None
    s = sorted(hits, key=lambda h: (h.kind != "canonical", h.term_id))[0]
    return MedicalMatch(id=s.term_id, term=s.canonical, category=s.category, similarity=1.0,
                        matched_via="canonical_name" if s.kind == "canonical" else "alias")
