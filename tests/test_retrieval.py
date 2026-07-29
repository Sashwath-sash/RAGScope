from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ragscope.chunking import ChunkConfig, chunk_document
from ragscope.ingestion import extract_document
from ragscope.retrieval import (
    OpenAIEmbeddingProvider,
    RetrievalEngine,
    RetrievalError,
    RetrievalMethod,
    VectorSearchUnavailableError,
    tokenize,
)


class FakeEmbeddingProvider:
    model_name = "fake-embedding-model"

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[tuple[str, ...]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(tuple(texts))
        return np.asarray([self.vectors[text] for text in texts], dtype=np.float32)


def _chunks():
    text = (
        "Applications close on 2 August at six PM. "
        + "filler " * 18
        + "\n"
        + "Employees receive breakfast and lunch at the office. "
        + "padding " * 18
        + "\n"
        + "Interviews take place at the Vellore campus. "
        + "context " * 18
    )
    document = extract_document("announcement.txt", text.encode())
    return chunk_document(
        document,
        ChunkConfig(size=25, overlap=0, min_tail_words=5),
    )


def _vectors(chunks) -> dict[str, list[float]]:
    return {
        chunks[0].text: [1.0, 0.0, 0.0],
        chunks[1].text: [0.0, 1.0, 0.0],
        chunks[2].text: [0.0, 0.0, 1.0],
        "When is the deadline?": [0.98, 0.02, 0.0],
        "When do applications close in August?": [0.98, 0.02, 0.0],
        "What food is provided?": [0.0, 0.99, 0.01],
    }


def test_tokenizes_casefolded_unicode_words() -> None:
    assert tokenize("Deadline: AUGUST 2 — Vellore!") == [
        "deadline",
        "august",
        "2",
        "vellore",
    ]


def test_keyword_search_ranks_exact_evidence_without_embeddings() -> None:
    chunks = _chunks()
    engine = RetrievalEngine(chunks)

    run = engine.search("registration applications August", "keyword", top_k=2)

    assert run.method is RetrievalMethod.KEYWORD
    assert run.results[0].chunk == chunks[0]
    assert run.results[0].keyword_score == pytest.approx(1.0)
    assert run.results[0].vector_score is None
    assert not engine.vector_index_ready


def test_keyword_search_returns_empty_when_nothing_matches() -> None:
    engine = RetrievalEngine(_chunks())

    run = engine.search("quantum blockchain", RetrievalMethod.KEYWORD)

    assert run.results == ()


def test_vector_search_uses_semantics_and_caches_document_embeddings() -> None:
    chunks = _chunks()
    embedder = FakeEmbeddingProvider(_vectors(chunks))
    engine = RetrievalEngine(chunks, embedder=embedder)

    first = engine.search("When is the deadline?", RetrievalMethod.VECTOR, top_k=2)
    second = engine.search("What food is provided?", RetrievalMethod.VECTOR, top_k=1)

    assert first.results[0].chunk == chunks[0]
    assert second.results[0].chunk == chunks[1]
    assert engine.vector_index_ready
    assert embedder.calls[0] == tuple(chunk.text for chunk in chunks)
    assert len(embedder.calls) == 3


def test_hybrid_search_exposes_both_component_scores() -> None:
    chunks = _chunks()
    embedder = FakeEmbeddingProvider(_vectors(chunks))
    engine = RetrievalEngine(chunks, embedder=embedder)

    run = engine.search(
        "When do applications close in August?",
        RetrievalMethod.HYBRID,
        top_k=3,
    )

    assert run.results[0].chunk == chunks[0]
    assert run.results[0].score == pytest.approx(1.0)
    assert run.results[0].keyword_score is not None
    assert run.results[0].vector_score is not None
    assert [result.rank for result in run.results] == [1, 2, 3]


def test_vector_search_requires_an_embedding_provider() -> None:
    engine = RetrievalEngine(_chunks())

    with pytest.raises(VectorSearchUnavailableError, match="embedding provider"):
        engine.search("deadline", RetrievalMethod.VECTOR)


@pytest.mark.parametrize("query", ["", "   "])
def test_rejects_blank_queries(query: str) -> None:
    engine = RetrievalEngine(_chunks())

    with pytest.raises(RetrievalError, match="blank"):
        engine.search(query, RetrievalMethod.KEYWORD)


def test_openai_provider_preserves_api_response_order() -> None:
    response = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[0.0, 1.0]),
            SimpleNamespace(index=0, embedding=[1.0, 0.0]),
        ]
    )
    fake_client = SimpleNamespace(
        embeddings=SimpleNamespace(create=lambda **_: response)
    )
    provider = OpenAIEmbeddingProvider(client=fake_client)

    matrix = provider.embed(["first", "second"])

    np.testing.assert_array_equal(
        matrix,
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
