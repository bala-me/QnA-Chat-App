"""
Stage 1 — PDF Extraction
========================
Responsibility: turn a PDF file into a list of PageRecord dicts.

Each PageRecord contains:
  - page_num        : 1-based page number
  - text            : cleaned plain text of that page
  - tables_md       : list of Markdown-serialised tables found on the page
  - section_heading : best-guess heading in scope at this page (from TOC)
  - metadata        : document-level metadata dict

Strategy:
  1. Try pdfplumber first (layout-aware, best for structured docs).
  2. Fall back to PyMuPDF if pdfplumber text is too thin.
  3. Extract tables via pdfplumber and serialise to Markdown.
  4. Harvest metadata from both the PDF file system and first-page heuristics.
"""

from __future__ import annotations
import re
import fitz          # PyMuPDF
import pdfplumber
from pathlib import Path
from typing import Any

from config import MIN_PAGE_CHARS, EXTRACTION_ENGINE
from logger import get_logger, stage_log

logger = get_logger()
STAGE  = "EXTRACT"


# ── Metadata helpers ──────────────────────────────────────────────────────

def _extract_file_metadata(pdf_path: Path) -> dict[str, Any]:
    """Pull metadata from PDF properties + filename."""
    meta: dict[str, Any] = {
        "source_file": pdf_path.name,
        "file_path":   str(pdf_path),
        "file_size_kb": round(pdf_path.stat().st_size / 1024, 1),
    }

    # PyMuPDF reads PDF metadata dict reliably
    doc = fitz.open(str(pdf_path))
    pdf_meta = doc.metadata or {}
    doc.close()

    meta["title"]    = pdf_meta.get("title", "").strip() or pdf_path.stem
    meta["author"]   = pdf_meta.get("author", "").strip() or "Unknown"
    meta["subject"]  = pdf_meta.get("subject", "").strip()
    meta["creator"]  = pdf_meta.get("creator", "").strip()
    meta["total_pages"] = fitz.open(str(pdf_path)).page_count
    return meta


def _heuristic_metadata(first_page_text: str, meta: dict) -> dict:
    """
    Scan the first page text for version, effective date, department.
    Regex-based — cheap, no LLM needed.
    """
    version_pat = re.compile(r'version\s*[:\-]?\s*(\d+[\.\d]*)', re.IGNORECASE)
    date_pat    = re.compile(
        r'effective\s+(date\s*[:\-]?\s*)?'
        r'(january|february|march|april|may|june|july|august|september|october|november|december)'
        r'\s+\d{1,2},?\s+\d{4}',
        re.IGNORECASE
    )
    dept_pat    = re.compile(r'department\s*[:\-]\s*([^\n]{4,60})', re.IGNORECASE)

    m = version_pat.search(first_page_text)
    if m:
        meta["version"] = m.group(1)

    m = date_pat.search(first_page_text)
    if m:
        meta["effective_date"] = m.group(0).strip()

    m = dept_pat.search(first_page_text)
    if m:
        meta["department"] = m.group(1).strip()

    return meta


# ── Table → Markdown ──────────────────────────────────────────────────────

def _table_to_markdown(table: list[list[str | None]]) -> str | None:
    """Convert a pdfplumber table (list-of-rows) to a Markdown table string."""
    if not table or len(table) < 2:
        return None

    def clean(cell):
        if cell is None:
            return ""
        return str(cell).replace("\n", " ").strip()

    header = [clean(c) for c in table[0]]
    if not any(header):          # skip empty header rows
        return None

    rows = [[clean(c) for c in row] for row in table[1:]]
    sep  = ["---"] * len(header)

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep)    + " |",
    ]
    for row in rows:
        # pad or truncate row to match header width
        padded = (row + [""] * len(header))[: len(header)]
        lines.append("| " + " | ".join(padded) + " |")

    return "\n".join(lines)


# ── TOC / heading tracker ────────────────────────────────────────────────

def _build_toc_index(pdf_path: Path) -> dict[int, str]:
    """
    Build a {page_num: heading} dict from the PDF outline (TOC).
    Falls back to an empty dict if the PDF has no TOC.
    Page numbers are 1-based.
    """
    doc = fitz.open(str(pdf_path))
    toc = doc.get_toc()          # [[level, title, page], ...]
    doc.close()

    index: dict[int, str] = {}
    for level, title, page in toc:
        if level <= 2:           # only top-level and second-level headings
            index[page] = title.strip()
    return index


def _resolve_heading(page_num: int, toc_index: dict[int, str]) -> str:
    """Return the most recent heading at or before page_num."""
    heading = ""
    for p in sorted(toc_index.keys()):
        if p <= page_num:
            heading = toc_index[p]
        else:
            break
    return heading


# ── Per-page cleaning ─────────────────────────────────────────────────────

def _clean_text(raw: str) -> str:
    """
    Remove common PDF artefacts:
      - Repeated header/footer boilerplate (lines that repeat across pages)
      - Control characters, ligature artefacts, excessive whitespace
    """
    if not raw:
        return ""
    # Remove common boilerplate patterns
    lines = raw.splitlines()
    cleaned = []
    for line in lines:
        stripped = line.strip()
        # Skip near-empty lines and typical footer patterns
        if not stripped:
            continue
        if re.match(r'^page\s+\d+\s+(of\s+\d+)?$', stripped, re.IGNORECASE):
            continue
        if re.match(r'^(confidential|internal use only|acme corporation)\s*[|\-]?', stripped, re.IGNORECASE):
            continue
        cleaned.append(stripped)

    text = " ".join(cleaned)
    # Fix ligature artefacts
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")
    # Collapse excessive whitespace
    text = re.sub(r'\s{3,}', '  ', text)
    return text.strip()


# ── Main extractor ────────────────────────────────────────────────────────

def extract_pdf(pdf_path: Path) -> list[dict[str, Any]]:
    """
    Extract all pages from a PDF.

    Returns a list of PageRecord dicts:
    {
        "page_num":        int,
        "text":            str,
        "tables_md":       list[str],   # Markdown tables found on this page
        "section_heading": str,
        "metadata":        dict,
    }
    """
    pdf_path = Path(pdf_path)
    stage_log(logger, STAGE, "info", f"Extracting: {pdf_path.name}")

    # ── Document-level metadata ──
    meta      = _extract_file_metadata(pdf_path)
    toc_index = _build_toc_index(pdf_path)

    pages: list[dict] = []

    with pdfplumber.open(str(pdf_path)) as pdf:
        for i, plumber_page in enumerate(pdf.pages):
            page_num = i + 1

            # ── Text extraction ──
            plumber_text = plumber_page.extract_text() or ""
            plumber_text = _clean_text(plumber_text)

            # Fall back to PyMuPDF if pdfplumber returns too little
            if len(plumber_text) < MIN_PAGE_CHARS and EXTRACTION_ENGINE == "pdfplumber":
                doc = fitz.open(str(pdf_path))
                fitz_text = _clean_text(doc[i].get_text("text"))
                doc.close()
                page_text = fitz_text if len(fitz_text) > len(plumber_text) else plumber_text
            else:
                page_text = plumber_text

            if len(page_text) < MIN_PAGE_CHARS:
                stage_log(logger, STAGE, "debug",
                          f"  Page {page_num}: skipping (too little text: {len(page_text)} chars)")
                continue

            # ── Table extraction ──
            raw_tables = plumber_page.extract_tables() or []
            tables_md  = []
            for raw_table in raw_tables:
                md = _table_to_markdown(raw_table)
                if md:
                    tables_md.append(md)

            # ── Heuristic metadata from first page ──
            if page_num == 1:
                meta = _heuristic_metadata(page_text, meta)

            # ── Build page record ──
            pages.append({
                "page_num":        page_num,
                "text":            page_text,
                "tables_md":       tables_md,
                "section_heading": _resolve_heading(page_num, toc_index),
                "metadata":        meta,
            })

    stage_log(logger, STAGE, "info",
              f"  Done — {len(pages)} pages extracted, "
              f"{sum(len(p['tables_md']) for p in pages)} tables found")
    return pages
