# CiteLens architecture

## Design goal

CiteLens separates retrieval quality from answer quality. A fluent answer is
not proof that the right evidence was found, so every run retains source
passages, component scores, ranks, timing, and citations.

## Ingestion and chunking

Uploaded files are validated by suffix, size, and extractable content. PDF
pages retain their original page numbers. Text is normalized with Unicode NFKC,
which converts PDF ligatures such as `ﬁ` to `fi`, joins broken hyphenated line
wraps, and collapses layout whitespace.

Chunk boundaries prefer complete sentences near the configured target size.
The chunker operates across page boundaries, allowing a sentence split by a
physical PDF page break to remain complete. Each chunk stores its starting and
ending page for accurate citation labels. Numbered PDF section headings are
turned into sentence boundaries so a heading is not glued to the first answer
sentence.

## Retrieval

BM25 handles exact terminology. BGE embeddings handle paraphrases. Hybrid
retrieval combines their ranks with Reciprocal Rank Fusion, avoiding invalid
comparisons between raw BM25 and cosine scores.

Corpus embeddings are cached by model name and document-chunk content. The
cache does not affect correctness, but avoids recomputing an unchanged
document after an application restart.

Hybrid mode retrieves more candidates than the requested output size. Near
duplicates are removed with token-set similarity, then a cross-encoder scores
the remaining query-passage pairs jointly. If the cross-encoder cannot load,
the engine returns the RRF order and records an actionable diagnostic.

## Generation and citations

Gemini Flash receives the question and only the selected evidence passages. The
prompt requires evidence-only answers and numbered source markers. Generated
citations are checked against the actual evidence list; an uncited or invalid
answer is rejected.

When Gemini is unavailable, a deterministic fallback extracts diverse, relevant
sentences from the reranked evidence. The interface identifies this fallback so
it never appears that an LLM generated the response.

## Evaluation

Retrieval quality:

- Hit@K
- Precision@K
- Recall@K
- Mean Reciprocal Rank
- nDCG@K
- latency

Answer trace quality:

- citation validity
- citation coverage
- refusal state
- source count

A known relevant evidence phrase is an explicit human label, not an
LLM-generated ground truth or expected answer. It is kept in Retrieval audit so
normal document questions are not conflated with evaluation data.

## Failure boundaries

- Keyword search remains usable if local models cannot load.
- Vector failures do not hide keyword results in Compare mode.
- Reranker failure falls back to RRF.
- Gemini failure falls back to deterministic grounded synthesis.
- Empty evidence produces an explicit refusal.
- Secrets and model caches are excluded from Git.
