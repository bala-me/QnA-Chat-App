"""
Central configuration for the RAG ingestion pipeline.
All open-source, fully offline — no API keys needed.
"""
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────
DOCS_DIR   = Path(r"C:\Chat_App\Docs")
CHROMA_DIR = Path(r"C:\Chat_App\chroma_db")
MODEL_DIR  = Path(r"C:\Chat_App\.cache\models")  # Sentence-Transformers cache
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ── Extraction ─────────────────────────────────────────────────────────────
MIN_PAGE_CHARS    = 20
EXTRACTION_ENGINE = "pdfplumber"

# ── Chunking ───────────────────────────────────────────────────────────────
CHUNK_SIZE    = 400    # approximate tokens (chars / 4)
CHUNK_OVERLAP = 80
MIN_CHUNK_CHARS = 80

# ── Embedding: Sentence-Transformers ──────────────────────────────────────
# Uses all-MiniLM-L6-v2: lightweight, fast, high-quality embeddings
# Pre-trained on 215M sentence pairs — no fine-tuning needed.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # HuggingFace model identifier
EMBEDDING_DIM   = 384                  # Fixed dimension for all-MiniLM-L6-v2
EMBEDDING_BATCH = 32                   # chunks per batch (for stable memory usage)

# ── Vector DB (ChromaDB — local, no server needed) ─────────────────────────
COLLECTION_NAME = "hr_policy_docs"
DISTANCE_FN     = "cosine"

# ── Retrieval ──────────────────────────────────────────────────────────────
TOP_K             = 5
SIMILARITY_THRESH = 0.3   # all-MiniLM-L6-v2 embeddings; normalized to [0, 1]

# ── Document categorization ─────────────────────────────────────────────────
# Static per-document category labels, stamped onto every chunk's metadata.
# Used to filter retrieval by category once the question is classified.
DOC_CATEGORIES = {
    "01_PTO_Leave_Policy.pdf":                "HR",
    "02_Travel_Expense_Policy.pdf":           "HR",
    "03_Code_of_Conduct_Ethics.pdf":          "Legal",
    "04_Data_Privacy_Security_Policy.pdf":    "Legal",
    "05_Employment_Law_Workplace_Rights.pdf": "Legal",
}
DEFAULT_CATEGORY = "General"
CATEGORIES = ["HR", "Legal"]

# ── Generation (LLM via Ollama — local, free, no API key) ──────────────────
# Requires `ollama serve` running locally with the model pulled:
#   ollama pull llama3.2
OLLAMA_HOST  = "http://localhost:11434"
LLM_MODEL    = "llama3.2"
LLM_TEMPERATURE = 0.1   # low temperature — favour faithful, grounded answers
LLM_MAX_CONTEXT_CHUNKS = TOP_K
