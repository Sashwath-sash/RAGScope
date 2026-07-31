"""Application-level orchestration for retrieval comparisons."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from citelens.evaluation import RetrievalMetrics, evaluate_results
from citelens.models import Chunk
from citelens.retrieval import (
    RetrievalEngine,
    RetrievalError,
    RetrievalMethod,
    RetrievalRun,
)


@dataclass(frozen=True, slots=True)
class MethodComparison:
    """One method's retrieval run, optional metrics, or safe API failure."""

    method: RetrievalMethod
    run: RetrievalRun | None
    metrics: RetrievalMetrics | None
    error: str | None = None

    def __post_init__(self) -> None:
        if self.run is None and self.error is None:
            raise ValueError("a comparison requires either a run or an error")
        if self.run is not None and self.error is not None:
            raise ValueError("a comparison cannot contain both a run and an error")
        if self.metrics is not None and self.run is None:
            raise ValueError("metrics require a successful retrieval run")

    @property
    def succeeded(self) -> bool:
        return self.run is not None


def find_relevant_chunk_ids(
    chunks: Sequence[Chunk],
    expected_phrase: str,
) -> frozenset[str]:
    """Find ground-truth chunks containing a user-provided evidence phrase."""

    needle = _normalized_phrase(expected_phrase)
    if not needle:
        return frozenset()
    return frozenset(
        chunk.chunk_id
        for chunk in chunks
        if needle in _normalized_phrase(chunk.text)
    )


def compare_retrieval_methods(
    engine: RetrievalEngine,
    query: str,
    *,
    top_k: int,
    relevant_chunk_ids: frozenset[str] | None = None,
    methods: Sequence[RetrievalMethod] = tuple(RetrievalMethod),
) -> tuple[MethodComparison, ...]:
    """Run each method independently so one API failure does not hide BM25."""

    comparisons: list[MethodComparison] = []
    for method in methods:
        try:
            run = engine.search(query, method, top_k=top_k)
            metrics = (
                evaluate_results(run.results, relevant_chunk_ids, k=top_k)
                if relevant_chunk_ids
                else None
            )
            comparisons.append(
                MethodComparison(method=method, run=run, metrics=metrics)
            )
        except RetrievalError as exc:
            comparisons.append(
                MethodComparison(
                    method=method,
                    run=None,
                    metrics=None,
                    error=_safe_error_message(exc),
                )
            )
    return tuple(comparisons)


def _normalized_phrase(text: str) -> str:
    return " ".join(text.casefold().split())


def _safe_error_message(error: Exception) -> str:
    return str(error)
