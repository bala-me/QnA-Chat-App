# RAG Pipeline - Q&A Application

First commit of QnA application with sentence-transformers embeddings.

## Embedding Model

This pipeline uses **all-MiniLM-L6-v2** from sentence-transformers for generating embeddings:

- **Lightweight**: 22M parameters, 384-dimensional embeddings
- **Pre-trained**: Trained on 215M sentence pairs (no fine-tuning needed)
- **Fast & Accurate**: Excellent for semantic similarity and retrieval
- **Offline**: Downloaded once to cache, then fully offline

### Why Sentence-Transformers?

- Produces higher-quality semantic embeddings than LSA
- Better at capturing meaning and synonymy
- Pre-trained on diverse data, generalizes well
- Significantly improves retrieval quality for natural language queries

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Place your PDF documents in the `Docs/` folder

3. Run the ingestion pipeline:
   ```bash
   python pipeline.py
   ```

4. Query:
   ```bash
   python pipeline.py --query "your question here"
   ```

## Configuration

Edit `config.py` to adjust:
- `CHUNK_SIZE`: Size of text chunks (default: 400 chars)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 80 chars)
- `TOP_K`: Number of results to retrieve (default: 5)
- `SIMILARITY_THRESH`: Minimum similarity threshold (default: 0.65)

## Architecture

1. **PDF Extraction** (`pdf_extractor.py`): Extract text & tables from PDFs
2. **Chunking** (`chunker.py`): Split documents into overlapping chunks
3. **Embedding** (`embedder.py`): Encode chunks using sentence-transformers
4. **Vector Store** (`vector_store.py`): Store in ChromaDB for retrieval
5. **Pipeline** (`pipeline.py`): Orchestrate the entire process