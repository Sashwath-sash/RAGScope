from __future__ import annotations

import numpy as np
import pytest

from ragscope.chunking import ChunkConfig, chunk_document
from ragscope.ingestion import extract_document
from ragscope.retrieval import (
    LocalCrossEncoderReranker,
    LocalEmbeddingProvider,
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


class FakeReranker:
    model_name = "fake-reranker"

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        del query
        return np.asarray(
            [1.0 if "breakfast" in text.casefold() else -1.0 for text in texts],
            dtype=np.float32,
        )


def _chunks():
    text = (
        "filler " * 18
        + "Applications close on 2 August at six PM. "
        + "padding " * 18
        + "Employees receive breakfast and lunch at the office. "
        + "context " * 18
        + "Interviews take place at the Vellore campus."
    )
    document = extract_document("announcement.txt", text.encode())
    return chunk_document(
        document,
        ChunkConfig(size=26, overlap=0, min_tail_words=5),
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


def test_hybrid_overfetches_and_reranks_candidates() -> None:
    chunks = _chunks()
    embedder = FakeEmbeddingProvider(_vectors(chunks))
    engine = RetrievalEngine(
        chunks,
        embedder=embedder,
        reranker=FakeReranker(),
    )

    run = engine.search("When is the deadline?", RetrievalMethod.HYBRID, top_k=1)

    assert run.results[0].chunk == chunks[1]
    assert run.results[0].reranker_score is not None
    assert run.results[0].fusion_score is not None


def test_vector_search_requires_an_embedding_provider() -> None:
    engine = RetrievalEngine(_chunks())

    with pytest.raises(VectorSearchUnavailableError, match="embedding provider"):
        engine.search("deadline", RetrievalMethod.VECTOR)


@pytest.mark.parametrize("query", ["", "   "])
def test_rejects_blank_queries(query: str) -> None:
    engine = RetrievalEngine(_chunks())

    with pytest.raises(RetrievalError, match="blank"):
        engine.search(query, RetrievalMethod.KEYWORD)


def test_local_provider_preserves_model_output_order() -> None:
    model = SimpleLocalModel(
        {
            "first": [1.0, 0.0],
            "second": [0.0, 1.0],
        }
    )
    provider = LocalEmbeddingProvider(model=model)

    matrix = provider.embed(["first", "second"])

    np.testing.assert_array_equal(
        matrix,
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )


def test_local_provider_reuses_document_embeddings_from_disk(tmp_path) -> None:
    first_model = SimpleLocalModel(
        {
            "first": [1.0, 0.0],
            "second": [0.0, 1.0],
        }
    )
    first = LocalEmbeddingProvider(model=first_model, cache_dir=tmp_path)
    expected = first.embed_documents(["first", "second"])

    second = LocalEmbeddingProvider(
        model=FailingLocalModel(),
        cache_dir=tmp_path,
    )
    actual = second.embed_documents(["first", "second"])

    np.testing.assert_array_equal(actual, expected)


class SimpleLocalModel:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    def embed(self, texts: list[str]):
        return (np.asarray(self.vectors[text], dtype=np.float32) for text in texts)


class FailingLocalModel:
    def embed(self, texts: list[str]):
        del texts
        raise AssertionError("the cached corpus should not be embedded again")


class SimpleRerankerModel:
    def rerank(self, query: str, texts: list[str]):
        del query
        return (float(len(text)) for text in texts)


def test_local_reranker_preserves_one_score_per_candidate() -> None:
    reranker = LocalCrossEncoderReranker(model=SimpleRerankerModel())

    scores = reranker.score("query", ["short", "a longer passage"])

    np.testing.assert_array_equal(scores, np.asarray([5.0, 16.0], dtype=np.float32))
