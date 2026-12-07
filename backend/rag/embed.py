"""
Sentence-Transformer embedding model loader and text encoder.

Uses a module-level singleton so the model is loaded once per process.
"""

import logging
import os
from functools import lru_cache
from typing import List

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

log = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


@lru_cache(maxsize=1)
def get_model():
    # Imported lazily so the offline backend and the test suite do not need torch.
    from sentence_transformers import SentenceTransformer

    log.info("Loading embedding model '%s'…", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    log.info("Embedding model ready (dim=%d).", EMBEDDING_DIM)
    return model


def embed_text(text: str) -> List[float]:
    """Embed a single string. Returns a normalized 384-dim float list."""
    if not text.strip():
        raise ValueError("Cannot embed empty text.")
    model = get_model()
    return model.encode(text, normalize_embeddings=True).tolist()


def embed_batch(texts: List[str], batch_size: int = 64) -> List[List[float]]:
    """
    Embed a list of strings in batches.

    Normalizes embeddings so cosine similarity == dot product,
    which pgvector uses internally for <=> distance.
    """
    if not texts:
        raise ValueError("texts list is empty.")
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return embeddings.tolist()
