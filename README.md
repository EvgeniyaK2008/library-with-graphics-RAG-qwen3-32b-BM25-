# PDF RAG System

Question-answering over PDF documents using hybrid retrieval (FAISS + BM25) and a local LLM via Ollama.

## How it works

1. Extracts text from PDF (with OCR fallback for scanned pages)
2. Splits text into overlapping chunks
3. Builds a hybrid index: dense vectors (FAISS) + keyword search (BM25)
4. On each query, retrieves top relevant chunks and passes them to an LLM

## Stack

- **Embeddings:** `intfloat/multilingual-e5-large` (sentence-transformers)
- **Vector search:** FAISS (IndexFlatIP)
- **Keyword search:** BM25 (rank-bm25)
- **LLM:** Ollama (default: `qwen3:32b`)
- **OCR:** Tesseract + PyMuPDF

## Setup

```bash
pip install -r requirements.txt
ollama pull qwen3:32b
```

Tesseract must be installed separately: https://github.com/tesseract-ocr/tesseract

## Usage

```bash
python rag.py path/to/document.pdf
```

The index is cached to `index.pkl` — subsequent runs load instantly without re-processing.

## Configuration

Edit constants at the top of `rag.py`:

| Variable | Default | Description |
|---|---|---|
| `MODEL` | `qwen3:32b` | Ollama model name |
| `EMBED_MODEL` | `intfloat/multilingual-e5-large` | Embedding model |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `OVERLAP` | `80` | Overlap between chunks |
| `OCR_DPI` | `300` | DPI for scanned pages |
