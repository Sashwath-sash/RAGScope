"""Keyword, vector, and hybrid retrieval with visible diagnostics."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from citelens.models import Chunk

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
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


class RerankingProvider(Protocol):
    """Minimal interface for a query-document cross-encoder."""

    model_name: str

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        """Return one relevance score for each candidate passage."""


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """One ranked chunk plus the scores used to rank it."""

    chunk: Chunk
    rank: int
    score: float
    keyword_score: float | None = None
    vector_score: float | None = None
    fusion_score: float | None = None
    reranker_score: float | None = None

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


class LocalEmbeddingProvider:
    """Generate free local embeddings with FastEmbed's ONNX runtime."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        model: Any | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self._model = model
        self.cache_dir = Path(cache_dir or Path.cwd() / ".model_cache")

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        cleaned = tuple(text.strip() for text in texts)
        if not cleaned:
            raise RetrievalError("at least one text is required for embedding")
        if any(not text for text in cleaned):
            raise RetrievalError("blank text cannot be embedded")

        try:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=str(self.cache_dir),
                )
            matrix = np.asarray(list(self._model.embed(list(cleaned))), dtype=np.float32)
        except RetrievalError:
            raise
        except Exception as exc:
            raise RetrievalError(
                "The local embedding model could not start. On the first run, "
                "connect to the internet so FastEmbed can download the model once."
            ) from exc

        if matrix.ndim != 2 or matrix.shape[0] != len(cleaned):
            raise RetrievalError("the local embedding model returned an unexpected shape")
        if not np.all(np.isfinite(matrix)):
            raise RetrievalError("the local embedding model returned invalid values")
        return matrix

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed corpus passages and reuse an on-disk content-addressed cache."""

        cleaned = _validate_embedding_input(texts)
        cache_path = self._document_cache_path(cleaned)
        try:
            if cache_path.is_file():
                cached = np.load(cache_path, allow_pickle=False)
                return _validate_embedding_matrix(cached, len(cleaned))
        except (OSError, ValueError, RetrievalError):
            pass

        matrix = self._embed_with_method(cleaned, "passage_embed")
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, matrix, allow_pickle=False)
        except OSError:
            # A read-only cache must never make otherwise valid retrieval fail.
            pass
        return matrix

    def embed_query(self, query: str) -> np.ndarray:
        """Embed one query through the model's query interface."""

        return self._embed_with_method([query], "query_embed")

    def _document_cache_path(self, texts: Sequence[str]) -> Path:
        digest = hashlib.sha256()
        digest.update(self.model_name.encode("utf-8"))
        for text in texts:
            encoded = text.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, byteorder="big"))
            digest.update(encoded)
        return self.cache_dir / "embeddings" / f"{digest.hexdigest()}.npy"

    def _embed_with_method(self, texts: Sequence[str], method_name: str) -> np.ndarray:
        cleaned = _validate_embedding_input(texts)
        try:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=str(self.cache_dir),
                )
            method = getattr(self._model, method_name, self._model.embed)
            matrix = np.asarray(list(method(list(cleaned))), dtype=np.float32)
        except Exception as exc:
            raise RetrievalError(
                "The local embedding model could not start. On the first run, "
                "connect to the internet so FastEmbed can download the model once."
            ) from exc
        return _validate_embedding_matrix(matrix, len(cleaned))


class LocalCrossEncoderReranker:
    """Rerank retrieved candidates locally by scoring query-passage pairs."""

    def __init__(
        self,
        *,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        model: Any | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self._model = model
        self.cache_dir = Path(cache_dir or Path.cwd() / ".model_cache")

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        normalized_query = query.strip()
        cleaned = tuple(text.strip() for text in texts)
        if not normalized_query or not cleaned or any(not text for text in cleaned):
            raise RetrievalError("reranking requires a query and candidate passages")
        try:
            if self._model is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._model = TextCrossEncoder(
                    model_name=self.model_name,
                    cache_dir=str(self.cache_dir),
                )
            raw_scores = np.asarray(
                list(self._model.rerank(normalized_query, list(cleaned))),
                dtype=np.float32,
            )
        except Exception as exc:
            raise RetrievalError(
                "The local reranker could not start. Connect to the internet once "
                "so FastEmbed can download its compact cross-encoder model."
            ) from exc
        if raw_scores.ndim != 1 or raw_scores.shape[0] != len(cleaned):
            raise RetrievalError("the local reranker returned an unexpected shape")
        if not np.all(np.isfinite(raw_scores)):
            raise RetrievalError("the local reranker returned invalid scores")
        return raw_scores


class RetrievalEngine:
    """Index chunks once and compare multiple retrieval strategies."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        embedder: EmbeddingProvider | None = None,
        reranker: RerankingProvider | None = None,
        rrf_constant: int = 60,
        candidate_multiplier: int = 3,
    ) -> None:
        if not chunks:
            raise RetrievalError("at least one chunk is required")
        if rrf_constant < 1:
            raise RetrievalError("rrf_constant must be positive")
        if candidate_multiplier < 1:
            raise RetrievalError("candidate_multiplier must be positive")

        self.chunks = tuple(chunks)
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_constant = rrf_constant
        self.candidate_multiplier = candidate_multiplier
        self.last_reranker_error: str | None = None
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
                candidate_k = min(
                    len(self.chunks),
                    max(top_k, top_k * self.candidate_multiplier),
                )
                candidates = self._rank_hybrid(
                    keyword_scores,
                    vector_scores,
                    candidate_k,
                )
                results = self._rerank_hybrid(normalized_query, candidates, top_k)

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
            document_embedder = getattr(
                self.embedder,
                "embed_documents",
                self.embedder.embed,
            )
            matrix = document_embedder([chunk.text for chunk in self.chunks])
            self._vector_matrix = _row_normalize(matrix)

        if query not in self._query_vectors:
            query_embedder = getattr(self.embedder, "embed_query", None)
            query_matrix = (
                query_embedder(query)
                if query_embedder is not None
                else self.embedder.embed([query])
            )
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
                fusion_score=float(normalized_fused[index]),
            )
            for rank, index in enumerate(candidate_indices, start=1)
        )

    def _rerank_hybrid(
        self,
        query: str,
        candidates: tuple[RetrievalResult, ...],
        top_k: int,
    ) -> tuple[RetrievalResult, ...]:
        diverse = _deduplicate_candidates(candidates)
        if self.reranker is None or not diverse:
            return _rerank_positions(diverse[:top_k])

        try:
            raw_scores = self.reranker.score(
                query,
                [candidate.chunk.text for candidate in diverse],
            )
            relevance = _sigmoid(raw_scores)
            order = _descending_indices(relevance)
            self.last_reranker_error = None
            selected = []
            for rank, index in enumerate(order[:top_k], start=1):
                candidate = diverse[index]
                selected.append(
                    RetrievalResult(
                        chunk=candidate.chunk,
                        rank=rank,
                        score=float(relevance[index]),
                        keyword_score=candidate.keyword_score,
                        vector_score=candidate.vector_score,
                        fusion_score=candidate.fusion_score,
                        reranker_score=float(relevance[index]),
                    )
                )
            return tuple(selected)
        except RetrievalError as exc:
            self.last_reranker_error = str(exc)
            return _rerank_positions(diverse[:top_k])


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


def _validate_embedding_matrix(matrix: np.ndarray, expected_rows: int) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] != expected_rows:
        raise RetrievalError("the local embedding model returned an unexpected shape")
    if not np.all(np.isfinite(array)):
        raise RetrievalError("the local embedding model returned invalid values")
    return array


def _validate_embedding_input(texts: Sequence[str]) -> tuple[str, ...]:
    cleaned = tuple(text.strip() for text in texts)
    if not cleaned or any(not text for text in cleaned):
        raise RetrievalError("non-blank text is required for embedding")
    return cleaned


def _normalize_nonnegative(values: np.ndarray) -> np.ndarray:
    clipped = np.maximum(np.asarray(values, dtype=np.float32), 0)
    maximum = float(np.max(clipped)) if clipped.size else 0.0
    if maximum == 0:
        return np.zeros_like(clipped)
    return clipped / maximum


def _descending_indices(scores: np.ndarray) -> list[int]:
    return sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=np.float32), -30, 30)
    return 1 / (1 + np.exp(-clipped))


def _deduplicate_candidates(
    candidates: Sequence[RetrievalResult],
    *,
    threshold: float = 0.62,
) -> tuple[RetrievalResult, ...]:
    selected: list[RetrievalResult] = []
    token_sets: list[set[str]] = []
    for candidate in candidates:
        tokens = set(tokenize(candidate.chunk.text))
        if any(_jaccard(tokens, existing) >= threshold for existing in token_sets):
            continue
        selected.append(candidate)
        token_sets.append(tokens)
    return tuple(selected)


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _rerank_positions(
    results: Sequence[RetrievalResult],
) -> tuple[RetrievalResult, ...]:
    return tuple(
        RetrievalResult(
            chunk=result.chunk,
            rank=rank,
            score=result.score,
            keyword_score=result.keyword_score,
            vector_score=result.vector_score,
            fusion_score=result.fusion_score,
            reranker_score=result.reranker_score,
        )
        for rank, result in enumerate(results, start=1)
    )
