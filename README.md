# RAGScope

RAGScope is an observable RAG workbench for comparing keyword, vector, and
hybrid retrieval. It exposes the evidence behind every answer and measures
retrieval quality instead of hiding the pipeline behind a chat box.

## Day 1 — milestone 1

The first milestone contains the document-processing foundation:

- PDF, TXT, and Markdown ingestion
- safe file validation and useful extraction errors
- page-aware text extraction
- deterministic word-based chunking with configurable overlap
- stable document and chunk identifiers
- automated ingestion and chunking tests

Retrieval, evaluation, and the Streamlit interface are intentionally added in
separate commits.

## Local setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest
```

Copy `.env.example` to `.env.local` only when configuring the OpenAI-powered
features. Never commit `.env.local`.

## Project structure

```text
ragscope/
  chunking.py   # text normalization and overlapping chunks
  ingestion.py  # file validation and page-aware extraction
  models.py     # shared immutable data structures
tests/
  test_chunking.py
  test_ingestion.py
```
