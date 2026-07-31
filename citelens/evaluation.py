"""Deterministic metrics for evaluating retrieval quality."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import fmean

from citelens.retrieval import RetrievalResult


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """A question with the chunk identifiers that contain valid evidence."""

    question: str
    relevant_chunk_ids: frozenset[str]

    def __post_init__(self) -> None:
        if not self.question.strip():
            raise ValueError("evaluation question cannot be blank")
        if not self.relevant_chunk_ids:
            raise ValueError("an evaluation case requires relevant chunks")


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    """Standard information-retrieval metrics for one or more queries."""

    hit_rate_at_k: float
    precision_at_k: float
    recall_at_k: float
    mean_reciprocal_rank: float
    ndcg_at_k: float

    def __post_init__(self) -> None:
        for name, value in (
            ("hit_rate_at_k", self.hit_rate_at_k),
            ("precision_at_k", self.precision_at_k),
            ("recall_at_k", self.recall_at_k),
            ("mean_reciprocal_rank", self.mean_reciprocal_rank),
            ("ndcg_at_k", self.ndcg_at_k),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")


def evaluate_results(
    results: Sequence[RetrievalResult],
    relevant_chunk_ids: Iterable[str],
    *,
    k: int,
) -> RetrievalMetrics:
    """Evaluate one ranked retrieval result list at cutoff K."""

    if k < 1:
        raise ValueError("k must be positive")
    relevant = frozenset(relevant_chunk_ids)
    if not relevant:
        raise ValueError("relevant_chunk_ids cannot be empty")

    selected = tuple(results[:k])
    retrieved_ids = tuple(result.chunk.chunk_id for result in selected)
    relevance = tuple(1 if chunk_id in relevant else 0 for chunk_id in retrieved_ids)
    relevant_retrieved = sum(relevance)

    reciprocal_rank = 0.0
    for rank, is_relevant in enumerate(relevance, start=1):
        if is_relevant:
            reciprocal_rank = 1 / rank
            break

    dcg = sum(
        is_relevant / math.log2(rank + 1)
        for rank, is_relevant in enumerate(relevance, start=1)
    )
    ideal_count = min(len(relevant), k)
    ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))

    return RetrievalMetrics(
        hit_rate_at_k=float(relevant_retrieved > 0),
        precision_at_k=relevant_retrieved / k,
        recall_at_k=relevant_retrieved / len(relevant),
        mean_reciprocal_rank=reciprocal_rank,
        ndcg_at_k=dcg / ideal_dcg if ideal_dcg else 0.0,
    )


def aggregate_metrics(metrics: Sequence[RetrievalMetrics]) -> RetrievalMetrics:
    """Average per-query metrics for a retrieval method."""

    if not metrics:
        raise ValueError("at least one metric result is required")
    return RetrievalMetrics(
        hit_rate_at_k=fmean(metric.hit_rate_at_k for metric in metrics),
        precision_at_k=fmean(metric.precision_at_k for metric in metrics),
        recall_at_k=fmean(metric.recall_at_k for metric in metrics),
        mean_reciprocal_rank=fmean(
            metric.mean_reciprocal_rank for metric in metrics
        ),
        ndcg_at_k=fmean(metric.ndcg_at_k for metric in metrics),
    )
