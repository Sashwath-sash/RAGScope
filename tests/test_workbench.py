from __future__ import annotations

import httpx
import numpy as np
from openai import APIConnectionError, AuthenticationError, RateLimitError

from ragscope.chunking import ChunkConfig, chunk_document
from ragscope.ingestion import extract_document
from ragscope.retrieval import RetrievalEngine, RetrievalMethod
from ragscope.workbench import (
    _safe_error_message,
    compare_retrieval_methods,
    find_relevant_chunk_ids,
)


class FakeEmbeddingProvider:
    model_name = "fake"

    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.calls = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return np.asarray([self.vector for _ in texts], dtype=np.float32)


def _chunks():
    document = extract_document(
        "handbook.txt",
        (
            "Keyword retrieval uses BM25 for exact terms. "
            + "padding " * 25
            + "Hybrid retrieval uses Reciprocal Rank Fusion. "
            + "context " * 25
            + "Evaluation measures ranking quality and latency. "
            + "metrics " * 25
        ).encode(),
    )
    return chunk_document(
        document,
        ChunkConfig(size=30, overlap=0, min_tail_words=5),
    )


def test_finds_relevant_chunks_with_normalized_phrase() -> None:
    chunks = _chunks()

    relevant = find_relevant_chunk_ids(chunks, " reciprocal   rank FUSION ")

    assert relevant == frozenset({chunks[1].chunk_id})


def test_compares_all_methods_and_calculates_metrics() -> None:
    chunks = _chunks()
    engine = RetrievalEngine(chunks, embedder=FakeEmbeddingProvider([1.0, 0.0]))
    relevant = find_relevant_chunk_ids(chunks, "Reciprocal Rank Fusion")

    comparisons = compare_retrieval_methods(
        engine,
        "Which method uses Reciprocal Rank Fusion?",
        top_k=2,
        relevant_chunk_ids=relevant,
    )

    assert [comparison.method for comparison in comparisons] == list(RetrievalMethod)
    assert all(comparison.succeeded for comparison in comparisons)
    assert all(comparison.metrics is not None for comparison in comparisons)
    assert comparisons[0].metrics.hit_rate_at_k == 1


def test_query_embedding_is_reused_across_vector_and_hybrid_search() -> None:
    chunks = _chunks()
    embedder = FakeEmbeddingProvider([1.0, 0.0])
    engine = RetrievalEngine(chunks, embedder=embedder)

    engine.search("same question", RetrievalMethod.VECTOR)
    engine.search("same question", RetrievalMethod.HYBRID)

    assert embedder.calls == 2  # one document batch and one shared query vector


def test_reports_actionable_openai_error_categories() -> None:
    request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    response_401 = httpx.Response(401, request=request)
    response_429 = httpx.Response(429, request=request)

    authentication = AuthenticationError(
        "invalid key",
        response=response_401,
        body=None,
    )
    quota = RateLimitError("quota", response=response_429, body=None)
    connection = APIConnectionError(request=request)

    assert "rejected the API key" in _safe_error_message(authentication)
    assert "credits" in _safe_error_message(quota)
    assert "could not connect" in _safe_error_message(connection)
