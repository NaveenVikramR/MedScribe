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

    import time

    import groq

    def extract(text):
        # Malformed LLM JSON: retry up to 3 times, then fail loudly (never record an
        # empty extraction). Rate limits: wait as long as Groq asks, up to 15 minutes;
        # a longer wait (daily cap) raises, and collect() keeps the finished cases.
        bad_json = 0
        while True:
            try:
                return [(c, None, None) for c in extract_medical_candidates(text)]
            except ValueError:
                bad_json += 1
                if bad_json == 3:
                    raise
            except groq.RateLimitError as e:
                wait = _retry_after(str(e))
                if wait > 900:
                    raise
                time.sleep(wait + 1)
    return extract, term_exists_exact, _default_retrieve


def backend_model(backend: str) -> str | None:
    """Which LLM produced the signals (production only); recorded in every output."""
    if backend != "production":
        return None
    from backend.correction.extractor import DEFAULT_MODEL
    return DEFAULT_MODEL


def _retry_after(msg: str) -> float:
    """Seconds from Groq's 'Please try again in 1h2m3.4s' / '120ms' (60 if absent)."""
    m = re.search(r"try again in ([\d.hms]+)", msg)
    parts = re.findall(r"([\d.]+)(ms|h|m|s)", m.group(1)) if m else []
    if not parts:
        return 60.0
    return sum(float(v) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[u] for v, u in parts)


BACKENDS = {"local": local_backend, "production": production_backend}


def collect(split_path: Path, backend: str, checkpoint: Path | None = None) -> dict:
    """With `checkpoint`, finished cases are saved after each case and reused on the
    next call (same split hash and backend only), so a run cut off by an API quota
    can resume. Each case is still extracted exactly once."""
    extract, identity, retrieve = BACKENDS[backend]()
    raw = split_path.read_bytes()
    doc = json.loads(raw)
    sha = hashlib.sha256(raw).hexdigest()
    cases: dict = {}
    if checkpoint and checkpoint.exists():
        cp = json.loads(checkpoint.read_text(encoding="utf-8"))
        if cp["split_sha256"] == sha and cp["backend"] == backend and cp["extractor_model"] == backend_model(backend):
            cases = cp["cases"]
    for c in doc["cases"]:
        if c["case_id"] in cases:
            continue
        cases[c["case_id"]] = collect_case(c["noisy_transcript"], extract, identity, retrieve)
        if checkpoint:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_text(json.dumps(dict(split_sha256=sha, backend=backend,
                                                  extractor_model=backend_model(backend), cases=cases)),
                                  encoding="utf-8")
    cases = {c["case_id"]: cases[c["case_id"]] for c in doc["cases"]}
    return dict(backend=backend, extractor_model=backend_model(backend), split=doc["split"],
                split_sha256=sha, top_k=TOP_K, cases=cases)
