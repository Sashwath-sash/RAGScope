# Day 1 engineering notes

Day 1 builds and tests the retrieval half of RAGScope. It deliberately stops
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

The interface uses an expected evidence phrase to construct a transparent
ground-truth set. This is suitable for interactive inspection. Day 2 adds a
versioned evaluation dataset for repeatable comparisons.

## Run the workbench

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Start with the bundled sample and its default question. Keyword search can run
offline. Vector and hybrid search require `OPENAI_API_KEY` in `.env.local`.

## Day 1 boundaries

The workbench does not generate final answers yet. It retrieves and evaluates
evidence only. Day 2 adds:

1. grounded response generation;
2. inline citations;
3. citation validation;
4. insufficient-evidence refusal;
5. repeatable evaluation cases;
6. final documentation and deployment.
