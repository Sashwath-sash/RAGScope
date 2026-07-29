"""Keyword, vector, and hybrid retrieval with visible diagnostics."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

from ragscope.models import Chunk

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
_TOKEN_PATTERN = re.compile(r"\b\w+\b", flags=re.UNICODE)


class RetrievalError(ValueError):
    """Base class for safe retrieval errors."""


class VectorSearchUnavailableError(RetrievalError):
    """Raised when vector retrieval is requested without an embedder."""


class RetrievalMethod(StrEnum):
    """Retrieval strategies supported by the workbench."""

    KEYWORD = "keyword"
    VECTOR = "vector"
    HYBRID = "hybrid"


class EmbeddingProvider(Protocol):
    """Minimal interface that keeps retrieval independent of one API client."""

    model_name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return one floating-point vector per input text."""


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """One ranked chunk plus the scores used to rank it."""

    chunk: Chunk
    rank: int
    score: float
    keyword_score: float | None = None
    vector_score: float | None = None

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError("rank must be one-based")
        if not np.isfinite(self.score):
            raise ValueError("retrieval score must be finite")


@dataclass(frozen=True, slots=True)
class RetrievalRun:
    """Results and timing for one retrieval request."""

    query: str
    method: RetrievalMethod
    results: tuple[RetrievalResult, ...]
    latency_ms: float

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("query cannot be blank")
        if self.latency_ms < 0:
            raise ValueError("latency cannot be negative")


class OpenAIEmbeddingProvider:
    """Generate embeddings through OpenAI's embeddings endpoint."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        client: Any | None = None,
        env_path: str | Path = ".env.local",
    ) -> None:
        self.model_name = model_name
        if client is None:
            load_dotenv(dotenv_path=env_path, override=False)
            client = OpenAI()
        self._client = client

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        cleaned = tuple(text.strip() for text in texts)
        if not cleaned:
            raise RetrievalError("at least one text is required for embedding")
        if any(not text for text in cleaned):
            raise RetrievalError("blank text cannot be embedded")

        response = self._client.embeddings.create(
            model=self.model_name,
            input=list(cleaned),
            encoding_format="float",
        )
        ordered = sorted(response.data, key=lambda item: item.index)
        matrix = np.asarray([item.embedding for item in ordered], dtype=np.float32)

        if matrix.ndim != 2 or matrix.shape[0] != len(cleaned):
            raise RetrievalError("the embedding response had an unexpected shape")
        if not np.all(np.isfinite(matrix)):
            raise RetrievalError("the embedding response contained invalid values")
        return matrix


class RetrievalEngine:
    """Index chunks once and compare multiple retrieval strategies."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        embedder: EmbeddingProvider | None = None,
        rrf_constant: int = 60,
    ) -> None:
        if not chunks:
            raise RetrievalError("at least one chunk is required")
        if rrf_constant < 1:
            raise RetrievalError("rrf_constant must be positive")

        self.chunks = tuple(chunks)
        self.embedder = embedder
        self.rrf_constant = rrf_constant
        self._tokenized_chunks = [tokenize(chunk.text) for chunk in self.chunks]
        self._bm25 = BM25Okapi(self._tokenized_chunks)
        self._vector_matrix: np.ndarray | None = None
        self._query_vectors: dict[str, np.ndarray] = {}

    @property
    def vector_index_ready(self) -> bool:
        """Whether document embeddings have already been computed."""

        return self._vector_matrix is not None

    def search(
        self,
        query: str,
        method: RetrievalMethod | str,
        *,
        top_k: int = 5,
    ) -> RetrievalRun:
        """Retrieve top chunks and retain component scores for inspection."""

        normalized_query = query.strip()
        if not normalized_query:
            raise RetrievalError("query cannot be blank")
        if top_k < 1:
            raise RetrievalError("top_k must be positive")

        selected_method = RetrievalMethod(method)
        started = perf_counter()
        keyword_scores = self._keyword_scores(normalized_query)

        if selected_method is RetrievalMethod.KEYWORD:
            results = self._rank_keyword(keyword_scores, top_k)
        else:
            vector_scores = self._vector_scores(normalized_query)
            if selected_method is RetrievalMethod.VECTOR:
                results = self._rank_vector(vector_scores, keyword_scores, top_k)
            else:
                results = self._rank_hybrid(keyword_scores, vector_scores, top_k)

        return RetrievalRun(
            query=normalized_query,
            method=selected_method,
            results=results,
            latency_ms=(perf_counter() - started) * 1_000,
        )

    def _keyword_scores(self, query: str) -> np.ndarray:
        query_tokens = tokenize(query)
        if not query_tokens:
            return np.zeros(len(self.chunks), dtype=np.float32)
        raw = np.asarray(self._bm25.get_scores(query_tokens), dtype=np.float32)
        return _normalize_nonnegative(raw)

    def _vector_scores(self, query: str) -> np.ndarray:
        if self.embedder is None:
            raise VectorSearchUnavailableError(
                "vector and hybrid search require an embedding provider"
            )
        if self._vector_matrix is None:
            matrix = self.embedder.embed([chunk.text for chunk in self.chunks])
            self._vector_matrix = _row_normalize(matrix)

        if query not in self._query_vectors:
            query_matrix = self.embedder.embed([query])
            self._query_vectors[query] = _row_normalize(query_matrix)[0]
        query_vector = self._query_vectors[query]
        similarities = self._vector_matrix @ query_vector
        return np.clip(similarities, -1.0, 1.0)

    def _rank_keyword(
        self,
        keyword_scores: np.ndarray,
        top_k: int,
    ) -> tuple[RetrievalResult, ...]:
        candidate_indices = [
            index
            for index in _descending_indices(keyword_scores)
            if keyword_scores[index] > 0
        ][:top_k]
        return tuple(
            RetrievalResult(
                chunk=self.chunks[index],
                rank=rank,
                score=float(keyword_scores[index]),
                keyword_score=float(keyword_scores[index]),
            )
            for rank, index in enumerate(candidate_indices, start=1)
        )

    def _rank_vector(
        self,
        vector_scores: np.ndarray,
        keyword_scores: np.ndarray,
        top_k: int,
    ) -> tuple[RetrievalResult, ...]:
        candidate_indices = _descending_indices(vector_scores)[:top_k]
        return tuple(
            RetrievalResult(
                chunk=self.chunks[index],
                rank=rank,
                score=float(vector_scores[index]),
                keyword_score=float(keyword_scores[index]),
                vector_score=float(vector_scores[index]),
            )
            for rank, index in enumerate(candidate_indices, start=1)
        )

    def _rank_hybrid(
        self,
        keyword_scores: np.ndarray,
        vector_scores: np.ndarray,
        top_k: int,
    ) -> tuple[RetrievalResult, ...]:
        keyword_order = [
            index
            for index in _descending_indices(keyword_scores)
            if keyword_scores[index] > 0
        ]
        vector_order = _descending_indices(vector_scores)
        keyword_ranks = {
            index: rank for rank, index in enumerate(keyword_order, start=1)
        }
        vector_ranks = {
            index: rank for rank, index in enumerate(vector_order, start=1)
        }

        fused = np.zeros(len(self.chunks), dtype=np.float32)
        for index in range(len(self.chunks)):
            if index in keyword_ranks:
                fused[index] += 1 / (self.rrf_constant + keyword_ranks[index])
            if index in vector_ranks:
                fused[index] += 1 / (self.rrf_constant + vector_ranks[index])
        normalized_fused = _normalize_nonnegative(fused)
        candidate_indices = _descending_indices(normalized_fused)[:top_k]

        return tuple(
            RetrievalResult(
                chunk=self.chunks[index],
                rank=rank,
                score=float(normalized_fused[index]),
                keyword_score=float(keyword_scores[index]),
                vector_score=float(vector_scores[index]),
            )
            for rank, index in enumerate(candidate_indices, start=1)
        )


def tokenize(text: str) -> list[str]:
    """Tokenize Unicode words for BM25 retrieval."""

    return _TOKEN_PATTERN.findall(text.casefold())


def _row_normalize(matrix: np.ndarray) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise RetrievalError("embeddings must be a two-dimensional matrix")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise RetrievalError("zero-length embedding vectors are not supported")
    return array / norms


def _normalize_nonnegative(values: np.ndarray) -> np.ndarray:
    clipped = np.maximum(np.asarray(values, dtype=np.float32), 0)
    maximum = float(np.max(clipped)) if clipped.size else 0.0
    if maximum == 0:
        return np.zeros_like(clipped)
    return clipped / maximum


def _descending_indices(scores: np.ndarray) -> list[int]:
    return sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))
