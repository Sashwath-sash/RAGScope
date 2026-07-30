# RAGScope

RAGScope is a local, observable RAG workbench. It answers questions with
page-level citations and also exposes the retrieval pipeline so keyword,
semantic, hybrid, and reranked results can be compared instead of trusted
blindly.

## What makes it different

- PDF, TXT, and Markdown ingestion with page metadata
- Unicode and PDF-ligature normalization
- sentence-aware chunks that can preserve sentences across page boundaries
- BM25 keyword retrieval
- local BGE embeddings through ONNX/FastEmbed
- Reciprocal Rank Fusion for hybrid retrieval
- candidate over-fetching, overlap deduplication, and local cross-encoder reranking
- grounded answers with validated `[1]`, `[2]` source markers
- deterministic evidence synthesis when a local LLM is unavailable
- separate **Ask** and **Compare** interfaces
- Hit@K, Precision@K, Recall@K, MRR, nDCG, latency, citation validity, and
  citation coverage diagnostics

No API key is required.

## Architecture

```text
PDF / TXT / Markdown
        |
        v
validated extraction + Unicode normalization
        |
        v
sentence-aware, page-tracked chunks
        |
        +-------------------+
        |                   |
        v                   v
      BM25          BGE vector search
        |                   |
        +------ RRF --------+
                 |
        over-fetch + deduplicate
                 |
                 v
       cross-encoder reranking
                 |
                 v
       grounded answer + citations
```

## Local setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m streamlit run app.py
```

The embedding and reranking models download once into the ignored
`.model_cache/` folder. Document embeddings are cached there by content hash,
so reopening an unchanged document is much faster and later runs can work
offline.

## Optional local LLM

RAGScope tries a local Ollama model first and automatically falls back to a
deterministic evidence synthesizer when Ollama is unavailable.

```powershell
ollama pull qwen2.5:1.5b
ollama serve
```

The fallback remains grounded and cited, but Ollama produces a more natural
explanation.

## Two workspaces

### Ask

The normal product experience:

1. upload a document;
2. ask a question;
3. receive one concise cited answer;
4. expand the supporting evidence and technical trace.

### Compare

The engineering/evaluation experience:

1. run keyword, vector, and reranked hybrid retrieval on the same query;
2. inspect top passages and component scores;
3. optionally label evidence with a known phrase;
4. compare formal retrieval metrics.

## Tests

```powershell
pytest
ruff check .
```

The tests cover validation, extraction, natural chunking, retrieval, fusion,
reranking, caching, metrics, citation validation, fallback generation, and the
Streamlit entry point.

## Project structure

```text
app.py                  # Ask and Compare Streamlit workspaces
ragscope/
  chunking.py           # normalization and sentence-aware chunks
  evaluation.py         # deterministic retrieval metrics
  generation.py         # Ollama, fallback synthesis, citation validation
  ingestion.py          # file validation and page-aware extraction
  models.py             # immutable document and chunk structures
  retrieval.py          # BM25, vectors, RRF, deduplication, reranking
  workbench.py          # comparison orchestration
samples/
  ragscope_handbook.md
tests/
docs/
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the design decisions and
failure handling.
