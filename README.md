# RAGScope

RAGScope is an observable RAG workbench for comparing keyword, vector, and
hybrid retrieval. It exposes the evidence behind every answer and measures
retrieval quality instead of hiding the pipeline behind a chat box.

## Run the Day 1 workbench

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The application opens with a bundled handbook and a prepared question. Keyword
retrieval works offline. Vector and hybrid retrieval read `OPENAI_API_KEY` from
the ignored `.env.local` file.

## Day 1 milestones

### Milestone 1: document processing

- PDF, TXT, and Markdown ingestion
- safe file validation and useful extraction errors
- page-aware text extraction
- deterministic word-based chunking with configurable overlap
- stable document and chunk identifiers
- automated ingestion and chunking tests

### Milestone 2: retrieval and metrics

- BM25 keyword retrieval
- OpenAI vector embeddings with cosine similarity
- hybrid retrieval using Reciprocal Rank Fusion
- lazy vector indexing so keyword-only searches make no API call
- Hit@K, Precision@K, Recall@K, MRR, and nDCG@K
- retrieval latency and component-score diagnostics

### Milestone 3: comparison workbench

- bundled sample or PDF/TXT/Markdown upload
- adjustable chunk size, overlap, and Top K
- side-by-side keyword, vector, and hybrid results
- component scores and source metadata for every passage
- expected-evidence phrase for transparent ground truth
- metric tables plus latency and nDCG charts
- isolated API failures so BM25 remains usable offline

See [`docs/DAY1.md`](docs/DAY1.md) for the architecture and metric definitions.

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
app.py          # Streamlit workbench
ragscope/
  chunking.py   # text normalization and overlapping chunks
  evaluation.py # retrieval-quality metrics
  ingestion.py  # file validation and page-aware extraction
  models.py     # shared immutable data structures
  retrieval.py  # keyword, vector, and hybrid retrieval
  workbench.py  # comparison orchestration and ground-truth helpers
samples/
  ragscope_handbook.md
tests/
  test_chunking.py
  test_evaluation.py
  test_ingestion.py
  test_retrieval.py
  test_workbench.py
  test_app.py
```
