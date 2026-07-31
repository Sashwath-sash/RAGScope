# Day 2 engineering notes

Day 2 turns the retrieval comparison prototype into CiteLens: an evidence-first
document intelligence application.

## Delivered

- replaced paid embeddings with local FastEmbed/BGE inference
- normalized PDF ligatures and preserved sentences across page breaks
- added hybrid candidate over-fetching and overlap deduplication
- added a local cross-encoder reranker with RRF fallback
- added Gemini-backed grounded generation
- added deterministic grounded answer fallback
- validated every generated citation against real evidence
- separated the user-facing Ask flow from the engineering Compare flow
- replaced walls of raw chunks with concise answers and expandable sources
- documented pipeline choices and failure handling

## Why the layers remain explicit

The project intentionally avoids LangChain, LlamaIndex, a vector database, and
FastAPI. For a single uploaded document, NumPy cosine search is sufficient and
keeps every ranking step inspectable. The smaller stack also makes the project
straightforward to explain in an interview.
