"""
Stage 2 — Chunking
==================
Splits PageRecords into retrieval-ready chunks.

Token counting: character-based approximation (1 token ≈ 4 chars).
Avoids tiktoken dependency which requires network access.

Each chunk is tagged with rich metadata for citation and filtering.
"""

from __future__ import annotations
import re
from typing import Any

from config import CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_CHARS, DOC_CATEGORIES, DEFAULT_CATEGORY
from logger import get_logger, stage_log

logger = get_logger()
STAGE  = "CHUNK"

CHARS_PER_TOKEN = 4   # conservative approximation


def _token_count(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def _token_slice(text: str, start_tok: int, end_tok: int) -> str:
    s = start_tok * CHARS_PER_TOKEN
    e = end_tok   * CHARS_PER_TOKEN
    return text[s:e]


def _split_paragraphs(text: str) -> list[str]:
    # Collapse single newlines (PDF line-wrap artefacts) into spaces
    normalised = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    paras = re.split(r'\n{2,}', normalised)
    return [p.strip() for p in paras if p.strip()]


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r'(?<=[.!?])\s+', text)
    return [p.strip() for p in parts if p.strip()]


def _merge_into_windows(paragraphs: list[str]) -> list[str]:
    """
    Merge paragraphs greedily into CHUNK_SIZE-token windows with overlap.
    """
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    overlap_text   = ""

    for para in paragraphs:
        para_tokens = _token_count(para)

        # Paragraph too large → split into sentences
        if para_tokens > CHUNK_SIZE:
            sentences = _split_sentences(para)
            for sent in sentences:
                st = _token_count(sent)
                if current_tokens + st > CHUNK_SIZE:
                    if current:
                        chunks.append(" ".join(current))
                        # overlap: keep last CHUNK_OVERLAP tokens worth of text
                        overlap_chars = CHUNK_OVERLAP * CHARS_PER_TOKEN
                        overlap_text  = " ".join(current)[-overlap_chars:]
                    current        = [overlap_text, sent] if overlap_text else [sent]
                    current_tokens = _token_count(" ".join(current))
                else:
                    current.append(sent)
                    current_tokens += st
            continue

        if current_tokens + para_tokens > CHUNK_SIZE:
            if current:
                chunks.append(" ".join(current))
                overlap_chars  = CHUNK_OVERLAP * CHARS_PER_TOKEN
                overlap_text   = " ".join(current)[-overlap_chars:]
            current        = [overlap_text, para] if overlap_text else [para]
            current_tokens = _token_count(" ".join(current))
        else:
            current.append(para)
            current_tokens += para_tokens

    if current:
        chunks.append(" ".join(current))

    return chunks


def _make_chunk_id(source_file: str, page_num: int, idx: int) -> str:
    stem = source_file.replace(".pdf", "").replace(" ", "_")[:40]
    return f"{stem}__p{page_num:03d}__c{idx:03d}"


def _table_to_markdown(table: list[list]) -> str | None:
    if not table or len(table) < 2:
        return None
    def clean(c):
        return str(c).replace("\n", " ").strip() if c else ""
    header = [clean(c) for c in table[0]]
    if not any(header):
        return None
    sep = ["---"] * len(header)
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join(sep) + " |"]
    for row in table[1:]:
        padded = ([clean(c) for c in row] + [""] * len(header))[:len(header)]
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def chunk_pages(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not pages:
        return []

    meta          = pages[0]["metadata"]
    doc_name      = meta.get("title", meta.get("source_file", "unknown"))
    source_file   = meta.get("source_file", "")
    version       = meta.get("version", "")
    effective_date = meta.get("effective_date", "")
    department    = meta.get("department", "")
    total_pages   = meta.get("total_pages", len(pages))
    category      = DOC_CATEGORIES.get(source_file, DEFAULT_CATEGORY)

    all_chunks: list[dict] = []
    chunk_idx = 0

    stage_log(logger, STAGE, "info", f"Chunking: {source_file} ({len(pages)} pages)")

    for page in pages:
        page_num = page["page_num"]
        heading  = page["section_heading"]

        # ── Prose chunks ──────────────────────────────────────────────────
        paras  = _split_paragraphs(page["text"])
        chunks = _merge_into_windows(paras)

        for raw in chunks:
            raw = raw.strip()
            if len(raw) < MIN_CHUNK_CHARS:
                continue
            all_chunks.append({
                "chunk_id":        _make_chunk_id(source_file, page_num, chunk_idx),
                "text":            raw,
                "token_count":     _token_count(raw),
                "char_count":      len(raw),
                "chunk_type":      "prose",
                "page_num":        page_num,
                "chunk_index":     chunk_idx,
                "section_heading": heading,
                "doc_name":        doc_name,
                "source_file":     source_file,
                "version":         version,
                "effective_date":  effective_date,
                "department":      department,
                "total_pages":     total_pages,
                "category":        category,
            })
            chunk_idx += 1

        # ── Table chunks (one per table, isolated) ─────────────────────────
        for table_md in page.get("tables_md", []):
            if len(table_md) < MIN_CHUNK_CHARS:
                continue
            prefix   = f"Section: {heading}\n\n" if heading else ""
            enriched = prefix + table_md
            all_chunks.append({
                "chunk_id":        _make_chunk_id(source_file, page_num, chunk_idx),
                "text":            enriched,
                "token_count":     _token_count(enriched),
                "char_count":      len(enriched),
                "chunk_type":      "table",
                "page_num":        page_num,
                "chunk_index":     chunk_idx,
                "section_heading": heading,
                "doc_name":        doc_name,
                "source_file":     source_file,
                "version":         version,
                "effective_date":  effective_date,
                "department":      department,
                "total_pages":     total_pages,
                "category":        category,
            })
            chunk_idx += 1

    prose = sum(1 for c in all_chunks if c["chunk_type"] == "prose")
    tables = sum(1 for c in all_chunks if c["chunk_type"] == "table")
    stage_log(logger, STAGE, "info",
              f"  Done — {len(all_chunks)} chunks ({prose} prose + {tables} table)")
    return all_chunks
