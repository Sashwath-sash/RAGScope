# CiteLens

**Evidence-first document intelligence.**

CiteLens answers questions from PDFs, text files, and Markdown documents with
the passages behind each answer kept visible and traceable. It is built for
work where a fluent answer alone is not enough: engineering specifications,
runbooks and SOPs, research reports, policy documents, and internal knowledge
bases.

## Why CiteLens instead of a normal LLM?

A general LLM can produce a plausible answer. CiteLens makes that answer
auditable.

- retrieves evidence before generation instead of treating the whole document as a prompt
- attaches page-level source markers to factual claims
- refuses when the selected evidence does not support the question
- exposes the evidence, ranks, scores, latency, and citation diagnostics
- measures retrieval with Hit@K, Precision@K, Recall@K, MRR, and nDCG

Documents are extracted and retrieved locally. Gemini receives only the
question and a small set of retrieved passages to synthesize the final answer;
the full document is not uploaded by CiteLens.

## How it works

```text
PDF / TXT / Markdown
        |
        v
page-aware extraction + sentence-aware chunks
        |
        +-------------------+
        |                   |
        v                   v
      BM25          BGE vector search
        |                   |
        +------ RRF --------+
                 |
     deduplicate + cross-encoder rerank
                 |
                 v
       Gemini answer + checked citations
```

## Product surfaces

### Answer

Ask a document a question and receive a concise, cited response. Open the
supporting passages to inspect exactly what informed it.

### Retrieval audit

Compare keyword, vector, and hybrid retrieval for the same query. A known
evidence phrase can label relevant passages for formal retrieval metrics. This
evaluates retrieval—not whether a user-written expected answer is correct.

## Stack

- Streamlit interface
- PyMuPDF extraction with page metadata
- FastEmbed BGE embeddings and local cosine similarity
- BM25 keyword retrieval
- Reciprocal Rank Fusion, deduplication, and cross-encoder reranking
- Gemini Flash for grounded answer synthesis
- pytest and Ruff for validation

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env.local
```

Create a Gemini key in [Google AI Studio](https://aistudio.google.com/apikey),
then add it to `.env.local`:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-flash-latest
```

Start the app:

```powershell
python -m streamlit run app.py
```

The local embedding and reranking models download once into `.model_cache/`.
Embeddings are cached by document content, so reopening an unchanged file is
faster.

## Quality checks

```powershell
pytest
ruff check .
```

## Project layout

```text
app.py                  # Streamlit product interface
citelens/               # retrieval and grounding engine
  chunking.py           # normalization and sentence-aware chunks
  evaluation.py         # retrieval metrics
  generation.py         # Gemini generation and citation validation
  ingestion.py          # page-aware file extraction
  retrieval.py          # BM25, vectors, RRF, deduplication, reranking
  workbench.py          # retrieval audit orchestration
samples/
  citelens_field_guide.md
tests/
docs/
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for design and failure-handling details.
