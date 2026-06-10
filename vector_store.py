"""
Stage 4 — Vector Store
======================
Responsibility: persist embeddings + metadata in ChromaDB and expose
a clean retrieval interface.

ChromaDB is 100% local and open-source — no cloud account needed.
It persists to disk at CHROMA_DIR and survives process restarts.

Key design decisions:
  - Upsert (not insert) → re-running the pipeline on updated docs
    replaces old chunks cleanly without duplicates.
  - Metadata is stored alongside every vector so retrieval returns
    everything needed to build a cited answer.
  - Batched upsert to stay within ChromaDB's recommended batch size.
  - Collection is created once with the chosen distance function;
    subsequent runs reuse it.
"""

from __future__ import annotations
import chromadb
from chromadb.config import Settings
from typing import Any

from config import (
    CHROMA_DIR, COLLECTION_NAME, DISTANCE_FN, TOP_K, SIMILARITY_THRESH
)
from logger import get_logger, stage_log

logger = get_logger()
STAGE  = "STORE"

UPSERT_BATCH = 100      # ChromaDB handles up to ~166 MB per batch; 100 is safe
_client: chromadb.PersistentClient | None = None
_collection = None


# ── Client & collection factory ───────────────────────────────────────────

def get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


def get_collection():
    global _collection
    if _collection is None:
        client = get_client()
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": DISTANCE_FN},
        )
        stage_log(logger, STAGE, "info",
                  f"Collection '{COLLECTION_NAME}' ready "
                  f"({_collection.count()} existing vectors, distance={DISTANCE_FN})")
    return _collection


# ── Metadata serialiser ───────────────────────────────────────────────────

def _safe_meta(chunk: dict) -> dict[str, Any]:
    """
    ChromaDB metadata values must be str | int | float | bool.
    Extract only the fields we want to store and coerce types.
    """
    return {
        "chunk_type":      str(chunk.get("chunk_type", "prose")),
        "page_num":        int(chunk.get("page_num", 0)),
        "chunk_index":     int(chunk.get("chunk_index", 0)),
        "token_count":     int(chunk.get("token_count", 0)),
        "char_count":      int(chunk.get("char_count", 0)),
        "section_heading": str(chunk.get("section_heading", "")),
        "doc_name":        str(chunk.get("doc_name", "")),
        "source_file":     str(chunk.get("source_file", "")),
        "version":         str(chunk.get("version", "")),
        "effective_date":  str(chunk.get("effective_date", "")),
        "department":      str(chunk.get("department", "")),
        "total_pages":     int(chunk.get("total_pages", 0)),
        "category":        str(chunk.get("category", "General")),
    }


# ── Upsert ────────────────────────────────────────────────────────────────

def upsert_chunks(chunks: list[dict[str, Any]]) -> int:
    """
    Upsert a list of embedded chunks into ChromaDB.
    Returns the total number of vectors now in the collection.
    """
    if not chunks:
        stage_log(logger, STAGE, "warning", "No chunks to upsert.")
        return 0

    # Validate all chunks have embeddings
    missing = [c["chunk_id"] for c in chunks if "embedding" not in c]
    if missing:
        raise ValueError(f"Chunks missing embeddings: {missing[:5]}")

    collection = get_collection()
    n = len(chunks)
    stage_log(logger, STAGE, "info", f"Upserting {n} chunks in batches of {UPSERT_BATCH}...")

    upserted = 0
    for start in range(0, n, UPSERT_BATCH):
        batch = chunks[start : start + UPSERT_BATCH]
        collection.upsert(
            ids        = [c["chunk_id"]  for c in batch],
            embeddings = [c["embedding"] for c in batch],
            documents  = [c["text"]      for c in batch],
            metadatas  = [_safe_meta(c)  for c in batch],
        )
        upserted += len(batch)

    total = collection.count()
    stage_log(logger, STAGE, "info",
              f"  Done — {upserted} chunks upserted. "
              f"Collection total: {total} vectors.")
    return total


# ── Retrieval ─────────────────────────────────────────────────────────────

def retrieve(
    query_embedding: list[float],
    top_k: int = TOP_K,
    filter_meta: dict | None = None,
) -> list[dict[str, Any]]:
    """
    Query ChromaDB with a pre-computed embedding.

    Args:
        query_embedding: normalised float list from embed_query()
        top_k:           max results to return
        filter_meta:     optional ChromaDB 'where' filter dict
                         e.g. {"source_file": "01_PTO_Leave_Policy.pdf"}

    Returns:
        List of result dicts sorted by descending similarity, each containing:
          - text, chunk_id, distance, similarity, and all metadata fields
    """
    collection = get_collection()

    kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results":        min(top_k, collection.count() or 1),
        "include":          ["documents", "metadatas", "distances"],
    }
    if filter_meta:
        kwargs["where"] = filter_meta

    results = collection.query(**kwargs)

    # Unpack ChromaDB's nested result format
    ids        = results["ids"][0]
    documents  = results["documents"][0]
    metadatas  = results["metadatas"][0]
    distances  = results["distances"][0]

    hits = []
    for cid, doc, meta, dist in zip(ids, documents, metadatas, distances):
        # ChromaDB cosine distance = 1 - cosine_similarity
        similarity = round(1.0 - dist, 4)
        if similarity < SIMILARITY_THRESH:
            continue
        hits.append({
            "chunk_id":   cid,
            "text":       doc,
            "similarity": similarity,
            "distance":   round(dist, 4),
            **meta,
        })

    return hits


# ── Collection stats ──────────────────────────────────────────────────────

def collection_stats() -> dict[str, Any]:
    """Return a summary dict about the current collection."""
    collection = get_collection()
    count = collection.count()

    # Sample a few records to show metadata variety
    if count > 0:
        sample = collection.peek(min(5, count))
        sample_meta = sample.get("metadatas", [])
    else:
        sample_meta = []

    docs = set(m.get("source_file", "") for m in sample_meta)
    return {
        "collection_name": COLLECTION_NAME,
        "total_vectors":   count,
        "embedding_dim":   384 if "MiniLM" in str(CHROMA_DIR) else "unknown",
        "distance_fn":     DISTANCE_FN,
        "chroma_dir":      str(CHROMA_DIR),
        "sample_docs":     list(docs),
    }
