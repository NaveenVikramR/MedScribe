"""
Collect gate inputs ("signals") once per case and cache them, so every
threshold setting can be replayed deterministically without re-running the
extractor or retriever.

Per candidate: raw span and offsets, the extractor's normalized term,
category and confidence, the identity-protection hit (if any) and the top-k
retrieval matches. That is exactly what backend.correction.service feeds to
the engine.

Backends:
  local       backend.local (rule extractor + trigram retriever). Offline, deterministic.
  production  Groq extractor + MiniLM/pgvector retriever. Needs GROQ_API_KEY,
              Postgres with the ingested dictionary and the embedding model.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Callable

from backend.correction.engine import db_category

TOP_K = 3  # production default (CorrectionConfig.top_k)


def _occurrences(text: str, raw: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(re.escape(raw), text, flags=re.IGNORECASE)]


def _match_dict(m) -> dict:
    d = {k: m[k] for k in ("id", "term", "category", "similarity") if k in m}
    d["matched_via"] = m.get("matched_via")
    if m.get("replacement"):
        d["replacement"] = m["replacement"]
    return d


def collect_case(text: str, extract: Callable, identity: Callable, retrieve: Callable) -> list[dict]:
    """`extract(text)` returns [(candidate, start|None, end|None)]."""
    out = []
    for cand, start, end in extract(text):
        spans = [(start, end)] if start is not None else _occurrences(text, cand.raw_term)
        ident = identity(cand.raw_term)
        rec = dict(raw_term=cand.raw_term, spans=spans, normalized_term=cand.normalized_term,
                   category=cand.category, confidence=cand.confidence, model=cand.model,
                   identity=_match_dict(ident) if ident else None, matches=[])
        if not ident and cand.normalized_term.strip():
            rec["matches"] = [_match_dict(m) for m in retrieve(cand.normalized_term, TOP_K, db_category(cand.category))]
        out.append(rec)
    return out


def local_backend():
    from backend.local.extractor import extract_with_offsets
    from backend.local.retriever import retrieve, term_exists_exact
    return extract_with_offsets, term_exists_exact, retrieve


def production_backend():  # pragma: no cover - needs Groq, Postgres and the embedding model
    from backend.correction.extractor import extract_medical_candidates
    from backend.correction.service import _default_retrieve
    from backend.rag.retrieve import term_exists_exact

    def extract(text):
        # The LLM occasionally returns malformed JSON; retry a few times, then fail loudly
        # (never silently record an empty extraction).
        for attempt in range(3):
            try:
                return [(c, None, None) for c in extract_medical_candidates(text)]
            except ValueError:
                if attempt == 2:
                    raise
    return extract, term_exists_exact, _default_retrieve


def backend_model(backend: str) -> str | None:
    """Which LLM produced the signals (production only); recorded in every output."""
    if backend != "production":
        return None
    from backend.correction.extractor import DEFAULT_MODEL
    return DEFAULT_MODEL


BACKENDS = {"local": local_backend, "production": production_backend}


def collect(split_path: Path, backend: str) -> dict:
    extract, identity, retrieve = BACKENDS[backend]()
    raw = split_path.read_bytes()
    doc = json.loads(raw)
    cases = {c["case_id"]: collect_case(c["noisy_transcript"], extract, identity, retrieve) for c in doc["cases"]}
    return dict(backend=backend, extractor_model=backend_model(backend), split=doc["split"],
                split_sha256=hashlib.sha256(raw).hexdigest(), top_k=TOP_K, cases=cases)
