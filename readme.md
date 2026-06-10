# HR/Legal Policy Q&A Chatbot (RAG)

This project lets you ask plain-English questions about company policy
documents (PDFs) and get an answer with page citations — like a mini
"chat with your documents" assistant.

It runs **completely on your own computer** — no paid APIs, no internet
required after setup.

## How it works (in plain terms)

1. **Read the PDFs** — every PDF in the `Docs/` folder (PTO policy, travel
   policy, code of conduct, etc.) is read page by page.
2. **Cut into chunks** — each page is split into smaller text chunks
   (a few paragraphs each), so the system can search at a fine-grained level.
3. **Tag each chunk** — every chunk is tagged with where it came from
   (file name, page number) and a category (`HR` or `Legal`).
4. **Turn text into numbers** — each chunk is converted into a list of
   numbers (an "embedding") that represents its meaning, using a small
   AI model. Similar meanings end up with similar numbers.
5. **Store in a database** — all these numbers are saved in a local
   vector database (ChromaDB) on disk.
6. **Ask a question** — when you ask something:
   - The question is also turned into numbers.
   - A small AI model first guesses whether your question is about
     `HR` or `Legal` topics, and narrows the search to that category.
   - The database finds the chunks whose numbers are most similar to
     your question (i.e. most relevant).
   - Those chunks, plus your question, are handed to a local AI chatbot
     model, which writes a final answer and quotes the source document
     and page number.

## Tech used (and why)

| Step | Tool | Why |
|------|------|-----|
| Read PDFs | `pdfplumber` | Extracts text and tables from PDF pages |
| Split into chunks | Custom Python (`chunker.py`) | Keeps related sentences/paragraphs together |
| Text → numbers (embeddings) | `sentence-transformers` (`all-MiniLM-L6-v2`) | Small, fast, free model that runs locally |
| Store & search numbers | `ChromaDB` | Simple local database built for this kind of search |
| Answer questions | `Ollama` running `llama3.2` | Free, local chatbot model — no API key, no cost |

Everything is open-source and free — nothing requires a paid account.

## Project files

```
pdf_extractor.py   - Step 1: read PDFs into pages of text
chunker.py         - Step 2: split pages into chunks + tag category
embedder.py        - Step 3: turn chunks into embeddings
vector_store.py     - Step 4: save/search embeddings in ChromaDB
generator.py       - Step 6: classify question + ask the chatbot model
pipeline.py        - Runs everything end-to-end
config.py          - All the settings in one place
Docs/              - Put your PDF policy documents here
chroma_db/         - The local database (created automatically)
```

## How to run it

1. Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```

2. Install [Ollama](https://ollama.com) and download the chatbot model
   (one-time, ~2GB):
   ```bash
   ollama pull llama3.2
   ```

3. Put your PDF files in the `Docs/` folder.

4. Process the documents (read, chunk, embed, store):
   ```bash
   python pipeline.py
   ```

5. Ask a question and get an AI-generated answer with sources:
   ```bash
   python pipeline.py --ask "How many PTO days do I get after 2 years?"
   ```

   Or just see the raw matching chunks without an AI answer:
   ```bash
   python pipeline.py --query-only "How many PTO days do I get after 2 years?"
   ```

## Settings you can tweak (`config.py`)

- `CHUNK_SIZE` / `CHUNK_OVERLAP` — how big each text chunk is, and how
  much chunks overlap with their neighbours.
- `TOP_K` — how many chunks to retrieve per question.
- `SIMILARITY_THRESH` — how similar a chunk must be to count as relevant.
- `DOC_CATEGORIES` — which category (`HR` / `Legal`) each PDF belongs to.
- `LLM_MODEL` — which Ollama model answers questions (default: `llama3.2`).
