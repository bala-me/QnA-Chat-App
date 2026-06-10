"""
RAG Ingestion Pipeline — Orchestrator
======================================
Stages:
  1. Extract  — pdfplumber → PageRecords (per document)
  2. Chunk    — semantic windowing → Chunks (per document)
  3. Embed    — sentence-transformers (all-MiniLM-L6-v2) encode all chunks
  4. Store    — ChromaDB upsert

Important: The embedding model is pre-trained, so every run produces the
same embeddings for the same text. No fitting phase needed.

Usage:
    # Run full ingestion pipeline
    python pipeline.py
    
    # Run ingestion + test query
    python pipeline.py --query "how many PTO days do I get?"
    
    # Skip ingestion, query existing DB only
    python pipeline.py --query-only "what is the hotel limit in NYC?"
"""

from __future__ import annotations
import sys
import time
import argparse
from pathlib import Path

from config              import DOCS_DIR, TOP_K
from pdf_extractor import extract_pdf
from chunker          import chunk_pages
from embedder        import fit_and_embed, embed_query
from vector_store       import upsert_chunks, retrieve, collection_stats
from generator           import generate_answer, classify_category
from logger             import get_logger, stage_log

logger = get_logger()
STAGE  = "PIPELINE"


def ingest_all(docs_dir: Path = DOCS_DIR) -> list[dict]:
    pdfs = sorted(docs_dir.glob("*.pdf"))
    if not pdfs:
        stage_log(logger, STAGE, "warning", f"No PDFs found in {docs_dir}")
        return []

    stage_log(logger, STAGE, "info", f"Found {len(pdfs)} PDF(s) in {docs_dir}")
    stage_log(logger, STAGE, "info", "═" * 62)

    t0 = time.perf_counter()

    # ── Stage 1 + 2: Extract & Chunk ALL docs ──────────────────────────
    stage_log(logger, STAGE, "info", "PHASE 1 — Extraction + Chunking")
    stage_log(logger, STAGE, "info", "-" * 62)

    doc_chunks: list[tuple[str, list[dict]]] = []
    page_counts: dict[str, int] = {}

    for pdf_path in pdfs:
        pages  = extract_pdf(pdf_path)
        chunks = chunk_pages(pages)
        doc_chunks.append((pdf_path.name, chunks))
        page_counts[pdf_path.name] = len(pages)

    all_chunks = [c for _, chunks in doc_chunks for c in chunks]
    stage_log(logger, STAGE, "info",
              f"  Total: {len(all_chunks)} chunks across {len(pdfs)} documents")

    # ── Stage 3: Embed all chunks with sentence-transformers ──────────────────
    stage_log(logger, STAGE, "info", "")
    stage_log(logger, STAGE, "info", "PHASE 2 — Embedding (sentence-transformers)")
    stage_log(logger, STAGE, "info", "-" * 62)

    all_chunks = fit_and_embed(all_chunks)

    # ── Stage 4: Upsert into ChromaDB ───────────────────────────────────
    stage_log(logger, STAGE, "info", "")
    stage_log(logger, STAGE, "info", "PHASE 3 — Vector Store Upsert")
    stage_log(logger, STAGE, "info", "-" * 62)

    total_vectors = upsert_chunks(all_chunks)

    elapsed = round(time.perf_counter() - t0, 1)

    # ── Summary ──────────────────────────────────────────────────────────
    stage_log(logger, STAGE, "info", "")
    stage_log(logger, STAGE, "info", "═" * 62)
    stage_log(logger, STAGE, "info", "  INGESTION COMPLETE")
    stage_log(logger, STAGE, "info", "═" * 62)

    # Per-doc stats
    chunk_map = {name: chunks for name, chunks in doc_chunks}
    results = []
    for pdf_path in pdfs:
        name   = pdf_path.name
        chunks = chunk_map[name]
        prose  = sum(1 for c in chunks if c["chunk_type"] == "prose")
        tables = sum(1 for c in chunks if c["chunk_type"] == "table")
        stage_log(logger, STAGE, "info",
                  f"  ✓ {name:<48s}  "
                  f"{page_counts[name]:3d} pages  "
                  f"{len(chunks):4d} chunks  "
                  f"({prose}p+{tables}t)")
        results.append({"file": name, "pages": page_counts[name],
                        "chunks": len(chunks), "prose": prose, "tables": tables})

    stage_log(logger, STAGE, "info", "-" * 62)
    stage_log(logger, STAGE, "info",
              f"  Total vectors in ChromaDB: {total_vectors}  |  "
              f"Elapsed: {elapsed}s")

    stats = collection_stats()
    stage_log(logger, STAGE, "info",
              f"  Collection: '{stats['collection_name']}'  "
              f"at {stats['chroma_dir']}")
    stage_log(logger, STAGE, "info", "═" * 62)

    return results


def query(question: str, top_k: int = TOP_K) -> list[dict]:
    """Retrieve top-K chunks for a question and print results."""
    stage_log(logger, STAGE, "info", f'Query: "{question}"')
    q_vec = embed_query(question)
    hits  = retrieve(q_vec, top_k=top_k)

    if not hits:
        stage_log(logger, STAGE, "info", "  No results above similarity threshold.")
        return []

    print(f"\n  Top {len(hits)} results:\n")
    for i, h in enumerate(hits, 1):
        print(f"  [{i}] similarity={h['similarity']:.3f}  "
              f"| {h['source_file']}  p.{h['page_num']}  [{h['chunk_type']}]")
        if h.get("section_heading"):
            print(f"      § {h['section_heading']}")
        snippet = h["text"].replace("\n", " ")
        print(f"      {snippet}{'...' if len(h['text']) > 300 else ''}\n")

    return hits


def ask(question: str, top_k: int = TOP_K) -> dict:
    """Classify the question, retrieve top-K chunks (filtered by category), and generate a grounded answer."""
    stage_log(logger, STAGE, "info", f'Question: "{question}"')

    category = classify_category(question)
    filter_meta = {"category": category} if category != "General" else None

    q_vec  = embed_query(question)
    hits   = retrieve(q_vec, top_k=top_k, filter_meta=filter_meta)
    result = generate_answer(question, hits)

    print(f"\n  Answer:\n  {result['answer']}\n")
    if result["sources"]:
        print("  Sources:")
        for s in result["sources"]:
            print(f"    - {s['source_file']} p.{s['page_num']} "
                  f"(similarity={s['similarity']})")
    print()

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Ingestion Pipeline")
    parser.add_argument("--docs-dir",   type=Path, default=DOCS_DIR)
    parser.add_argument("--query",      type=str,  default=None,
                        help="Run a test query after ingestion")
    parser.add_argument("--query-only", type=str,  default=None,
                        help="Skip ingestion, query existing DB only")
    parser.add_argument("--ask",        type=str,  default=None,
                        help="Skip ingestion, retrieve + generate an LLM answer")
    parser.add_argument("--top-k",      type=int,  default=TOP_K)
    args = parser.parse_args()

    if args.query_only:
        query(args.query_only, top_k=args.top_k)
    elif args.ask:
        ask(args.ask, top_k=args.top_k)
    else:
        ingest_all(docs_dir=args.docs_dir)
        if args.query:
            print()
            query(args.query, top_k=args.top_k)
