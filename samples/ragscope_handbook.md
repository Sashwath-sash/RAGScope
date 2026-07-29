# RAGScope Product Handbook

## Purpose

RAGScope is an observable retrieval workbench. It helps engineers compare the
evidence returned by different search strategies before a language model
generates an answer. The project treats retrieval quality as a measurable
engineering problem rather than hiding it behind a chat interface.

## Document processing

Uploaded PDF, text, and Markdown documents are extracted in memory. Text is
cleaned and split into overlapping, page-aware chunks. Each chunk retains its
document name, page number, word range, and stable identifier so later answers
can cite the original evidence.

The default configuration uses chunks of 220 words with a 40-word overlap.
Overlap protects context near chunk boundaries, but excessive overlap increases
index size and can return repetitive evidence.

## Retrieval strategies

Keyword retrieval uses BM25 to reward passages containing exact query terms.
It is especially useful for product codes, names, dates, and uncommon technical
phrases.

Vector retrieval converts passages and questions into embeddings. Cosine
similarity then ranks passages by meaning, allowing differently worded questions
to find relevant evidence.

Hybrid retrieval combines the keyword and vector rankings using Reciprocal Rank
Fusion. RRF uses rank positions instead of trying to directly combine BM25 and
cosine scores, which have different numerical scales.

## Evaluation

RAGScope calculates Hit Rate at K, Precision at K, Recall at K, Mean Reciprocal
Rank, and normalized Discounted Cumulative Gain. A user supplies a short phrase
from the expected evidence, and chunks containing that phrase become the
ground-truth set for the current comparison.

Hit Rate checks whether any correct evidence appears in the top results.
Precision measures how many returned positions are relevant. Recall measures how
much of the known evidence was found. Mean Reciprocal Rank rewards placing the
first relevant result close to rank one. nDCG rewards putting all relevant
results in the best order.

## Reliability rules

Keyword retrieval remains available when an embedding provider is unavailable.
Vector and hybrid failures are isolated so they do not erase successful keyword
results. Blank questions, unsupported documents, zero-length embedding vectors,
and malformed embedding responses are rejected with explicit errors.

Day 2 adds grounded answer generation, citation validation, insufficient-
evidence handling, a prepared evaluation dataset, and final deployment.
