"""
Stage 5 — Generation (Ollama)
==============================
Takes the user's question + retrieved chunks and produces a grounded
answer with citations, using a local LLM served by Ollama.

Why Ollama + llama3.2:
  - 100% local, free, no API key — fits the offline RAG pipeline.
  - 3B model is small enough to run on CPU but follows instructions
    well enough for grounded QnA over short contexts.

Requires:
  - Ollama running locally (`ollama serve`, usually auto-started)
  - Model pulled once: `ollama pull llama3.2`
"""

from __future__ import annotations
import requests
from typing import Any

from config import (
    OLLAMA_HOST, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_CONTEXT_CHUNKS,
    CATEGORIES, DEFAULT_CATEGORY,
)
from logger import get_logger, stage_log

logger = get_logger()
STAGE  = "GENERATE"

CLASSIFY_STAGE = "CLASSIFY"

CLASSIFY_PROMPT = (
    "You are routing a question to the right policy document category.\n\n"
    "Categories:\n"
    "- HR: paid time off (PTO), vacation/leave accrual, travel and expense reimbursement, employee benefits.\n"
    "- Legal: code of conduct, ethics, data privacy and security, employment law, workplace rights, compliance.\n"
    f"- {DEFAULT_CATEGORY}: anything that does not clearly fit HR or Legal.\n\n"
    f"Respond with ONLY one word: {', '.join(CATEGORIES)}, or {DEFAULT_CATEGORY}.\n\n"
    "Examples:\n"
    "Question: How many PTO days do I get after 2 years?\n"
    "Answer: HR\n\n"
    "Question: What is the policy on harassment in the workplace?\n"
    "Answer: Legal\n\n"
    "Question: hello\n"
    f"Answer: {DEFAULT_CATEGORY}\n\n"
    "Question: {question}\n"
    "Answer:"
)


def classify_category(question: str) -> str:
    """
    Classify a question into one of CATEGORIES (or DEFAULT_CATEGORY) using
    the local LLM. Used to filter retrieval to a document category.
    """
    try:
        resp = requests.post(
            f"{OLLAMA_HOST}/api/chat",
            json={
                "model": LLM_MODEL,
                "messages": [
                    {"role": "user", "content": CLASSIFY_PROMPT.format(question=question)},
                ],
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=60,
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(
            f"Could not reach Ollama at {OLLAMA_HOST}. "
            f"Make sure Ollama is running (`ollama serve`) and the model "
            f"is pulled (`ollama pull {LLM_MODEL}`)."
        ) from e

    raw = resp.json()["message"]["content"].strip()

    for cat in CATEGORIES:
        if cat.lower() in raw.lower():
            stage_log(logger, CLASSIFY_STAGE, "info", f'  "{question}" -> {cat}')
            return cat

    stage_log(logger, CLASSIFY_STAGE, "info", f'  "{question}" -> {DEFAULT_CATEGORY}')
    return DEFAULT_CATEGORY

SYSTEM_PROMPT = (
    "You are an HR policy assistant. Answer the user's question using ONLY "
    "the information in the provided context excerpts. "
    "Cite the source document and page number for any fact you use, "
    "in the form (source, p.N). "
    "If the context does not contain enough information to answer, say so "
    "plainly instead of guessing."
)


def _build_context(hits: list[dict[str, Any]]) -> str:
    blocks = []
    for i, h in enumerate(hits[:LLM_MAX_CONTEXT_CHUNKS], 1):
        blocks.append(
            f"[{i}] Source: {h.get('source_file', 'unknown')}, "
            f"p.{h.get('page_num', '?')}\n{h['text']}"
        )
    return "\n\n".join(blocks)


def generate_answer(question: str, hits: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Generate a grounded answer for `question` given retrieved chunks `hits`.

    Returns:
        {"answer": str, "sources": [{"source_file", "page_num", "similarity"}], "model": str}
    """
    if not hits:
        return {
            "answer": "I couldn't find anything relevant to that question in the indexed documents.",
            "sources": [],
            "model": LLM_MODEL,
        }

    context = _build_context(hits)
    user_prompt = (
        f"Context excerpts:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer concisely, citing sources as (source, p.N)."
    )

    stage_log(logger, STAGE, "info", f'Generating answer with {LLM_MODEL}...')

    try:
        resp = requests.post(
            f"{OLLAMA_HOST}/api/chat",
            json={
                "model": LLM_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": LLM_TEMPERATURE},
            },
            timeout=120,
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(
            f"Could not reach Ollama at {OLLAMA_HOST}. "
            f"Make sure Ollama is running (`ollama serve`) and the model "
            f"is pulled (`ollama pull {LLM_MODEL}`)."
        ) from e

    answer_text = resp.json()["message"]["content"].strip()

    sources = [
        {
            "source_file": h.get("source_file", "unknown"),
            "page_num": h.get("page_num"),
            "similarity": h.get("similarity"),
        }
        for h in hits[:LLM_MAX_CONTEXT_CHUNKS]
    ]

    stage_log(logger, STAGE, "info", "  Done.")
    return {"answer": answer_text, "sources": sources, "model": LLM_MODEL}
