from __future__ import annotations

import pytest

from citelens.chunking import chunk_document
from citelens.evaluation import aggregate_metrics, evaluate_results
from citelens.ingestion import extract_document
from citelens.retrieval import RetrievalResult


def _ranked_results():
    chunks = chunk_document(
        extract_document(
            "evidence.txt",
            ("first evidence " * 300).encode(),
        )
    )
    return tuple(
        RetrievalResult(chunk=chunk, rank=rank, score=1 / rank)
        for rank, chunk in enumerate(chunks, start=1)
    )


def test_calculates_metrics_at_cutoff() -> None:
    results = _ranked_results()
    relevant = {results[1].chunk.chunk_id, results[2].chunk.chunk_id}

    metrics = evaluate_results(results, relevant, k=3)

    assert metrics.hit_rate_at_k == 1
    assert metrics.precision_at_k == pytest.approx(2 / 3)
    assert metrics.recall_at_k == 1
    assert metrics.mean_reciprocal_rank == pytest.approx(1 / 2)
    assert 0 < metrics.ndcg_at_k < 1


def test_missing_evidence_produces_zero_metrics() -> None:
    results = _ranked_results()

    metrics = evaluate_results(results, {"not-retrieved"}, k=3)

    assert metrics.hit_rate_at_k == 0
    assert metrics.precision_at_k == 0
    assert metrics.recall_at_k == 0
    assert metrics.mean_reciprocal_rank == 0
    assert metrics.ndcg_at_k == 0


def test_precision_uses_requested_k_when_fewer_results_exist() -> None:
    (result, *_) = _ranked_results()

    metrics = evaluate_results([result], {result.chunk.chunk_id}, k=3)

    assert metrics.precision_at_k == pytest.approx(1 / 3)


def test_aggregates_query_metrics() -> None:
    results = _ranked_results()
    first = evaluate_results(results, {results[0].chunk.chunk_id}, k=2)
    second = evaluate_results(results, {"missing"}, k=2)

    aggregate = aggregate_metrics([first, second])

    assert aggregate.hit_rate_at_k == pytest.approx(0.5)
    assert aggregate.mean_reciprocal_rank == pytest.approx(0.5)


def test_rejects_invalid_evaluation_inputs() -> None:
    with pytest.raises(ValueError, match="positive"):
        evaluate_results([], {"chunk"}, k=0)
    with pytest.raises(ValueError, match="empty"):
        evaluate_results([], set(), k=1)
    with pytest.raises(ValueError, match="at least one"):
        aggregate_metrics([])
