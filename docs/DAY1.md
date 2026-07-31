# Day 1 engineering notes

Day 1 builds and tests the retrieval half of CiteLens. It deliberately stops
before language-model answer generation so each layer can be inspected and
committed independently.

## Architecture

```text
PDF / TXT / Markdown
        |
        v
validated extraction
        |
        v
page-aware overlapping chunks
        |
        +----------------------+----------------------+
        |                      |                      |
        v                      v                      v
   BM25 ranking         vector embeddings        hybrid RRF
        |                      |                      |
        +----------------------+----------------------+
                               |
                               v
                evidence, component scores, latency
                               |
                               v
             Hit@K, Precision@K, Recall@K, MRR, nDCG
```

## Why three retrieval strategies?

BM25 and cosine similarity do not solve exactly the same problem. BM25 is
strong when important words appear literally. Embeddings are useful when the
question and evidence use different wording. Reciprocal Rank Fusion combines
their rank positions without pretending their raw scores are directly
comparable.

## Metric interpretation

- **Hit@K:** at least one relevant chunk appears in the first K results.
- **Precision@K:** relevant results divided by K.
- **Recall@K:** retrieved relevant chunks divided by all known relevant chunks.
- **MRR:** reciprocal rank of the first relevant result.
- **nDCG@K:** ranking quality when several chunks may be relevant.

The interface uses a known relevant evidence phrase to construct a transparent
ground-truth set. This is suitable for interactive inspection without claiming
that an LLM-created label is objective ground truth.

## Run CiteLens

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Start with the bundled sample and its default question. All three methods run
locally. The first vector or hybrid search downloads
`BAAI/bge-small-en-v1.5`; later searches can run offline.

## Day 1 boundary

This checkpoint intentionally covered evidence retrieval and evaluation only.
Grounded generation, citation validation, reranking, and the answer-first
interface are documented in `DAY2.md`.
