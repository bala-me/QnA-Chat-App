"""
Stage 3 — Embedding (Sentence-Transformers)
==============================================
Uses pre-trained all-MiniLM-L6-v2 model for high-quality embeddings.

Why all-MiniLM-L6-v2:
  - Lightweight: 22M params, 384-dim embeddings (fast inference)
  - Pre-trained on 215M sentence pairs (generalises well)
  - Mean Pooling strategy for full-sequence understanding
  - Excellent for semantic similarity and retrieval tasks
  - Fully offline — downloaded once, cached locally

Strategy:
  - Load model from HuggingFace (or cache)
  - Encode all chunks in batches
  - L2 normalisation for cosine similarity (= dot product after norm)
  - Same interface as before: fit_and_embed(), embed_query()
"""

from __future__ import annotations
import numpy as np
from pathlib import Path

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError(
        "sentence-transformers not installed. "
        "Run: pip install sentence-transformers"
    )

from config import EMBEDDING_MODEL, EMBEDDING_DIM, EMBEDDING_BATCH, MODEL_DIR
from logger import get_logger, stage_log

logger     = get_logger()
STAGE      = "EMBED"

_model: SentenceTransformer | None = None


# ── Model loading ──────────────────────────────────────────────────────────

def _get_model() -> SentenceTransformer:
    """
    Lazy-load the sentence-transformer model.
    Model is cached in HuggingFace cache dir (~400MB for MiniLM).
    """
    global _model
    if _model is not None:
        return _model

    stage_log(logger, STAGE, "info", f"Loading {EMBEDDING_MODEL}...")
    _model = SentenceTransformer(EMBEDDING_MODEL)
    stage_log(logger, STAGE, "info", f"  Model loaded. Embedding dim: {EMBEDDING_DIM}")
    return _model


# ── Fit + embed corpus ────────────────────────────────────────────────────

def fit_and_embed(chunks: list[dict]) -> list[dict]:
    """
    Encode all chunks using the pre-trained sentence-transformer model.
    No fitting needed — model is pre-trained.
    """
    model = _get_model()
    texts = [c["text"] for c in chunks]
    n = len(texts)
    
    stage_log(logger, STAGE, "info", f"Encoding {n} chunks in batches of {EMBEDDING_BATCH}...")

    # Encode in batches for stability
    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2 norm for cosine similarity
        show_progress_bar=False,
    )

    # Stamp embeddings onto chunks
    for chunk, vec in zip(chunks, embeddings):
        chunk["embedding"] = vec.tolist()

    stage_log(
        logger, STAGE, "info",
        f"  Done — {n} chunks encoded (dim={EMBEDDING_DIM})"
    )
    return chunks


# ── Query embedding ───────────────────────────────────────────────────────

def embed_query(query: str) -> list[float]:
    """
    Embed a query using the pre-trained sentence-transformer model.
    """
    model = _get_model()
    vec = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vec.tolist()


# ── Compat shim (called by pipeline.py) ──────────────────────────────────

def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Called by pipeline.py.
    Since the model is pre-trained (not corpus-specific), every run
    encodes the chunks the same way.
    """
    return fit_and_embed(chunks)
