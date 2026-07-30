from __future__ import annotations

from dataclasses import replace

from ragscope.chunking import chunk_document
from ragscope.generation import (
    AnswerGenerationError,
    ExtractiveAnswerProvider,
    GroundedAnswerService,
)
from ragscope.ingestion import extract_document
from ragscope.retrieval import RetrievalResult


def _evidence() -> tuple[RetrievalResult, ...]:
    document = extract_document(
        "paper.txt",
        (
            b"The grandfather paradox describes a traveller who prevents their "
            b"own existence. The contradiction appears because the traveller "
            b"must both exist and not exist. Consistent histories forbid that "
            b"combination while still allowing other time travel scenarios."
        ),
    )
    (chunk,) = chunk_document(document)
    first = RetrievalResult(chunk=chunk, rank=1, score=0.9)
    return (first, replace(first, rank=2, score=0.8),)


class ValidProvider:
    model_name = "valid-local-model"

    def generate(self, question, evidence):
        del question, evidence
        return "The scenario creates a contradiction [1]."


class InvalidProvider:
    model_name = "invalid-local-model"

    def generate(self, question, evidence):
        del question, evidence
        raise AnswerGenerationError("local model unavailable")


def test_accepts_grounded_local_model_answer() -> None:
    answer = GroundedAnswerService(primary=ValidProvider()).answer(
        "What is the paradox?",
        _evidence(),
    )

    assert answer.mode == "local LLM"
    assert answer.citation_validity == 1
    assert answer.citations[0].number == 1


def test_falls_back_to_grounded_extractive_answer() -> None:
    answer = GroundedAnswerService(primary=InvalidProvider()).answer(
        "Explain the grandfather paradox",
        _evidence(),
    )

    assert answer.mode == "extractive fallback"
    assert answer.warning == "local model unavailable"
    assert answer.citations
    assert "[1]" in answer.text
    assert answer.text.count("[") == 1


def test_refuses_when_no_evidence_exists() -> None:
    answer = GroundedAnswerService().answer("Unknown question", ())

    assert answer.refused
    assert answer.citations == ()


def test_extractive_provider_is_deterministic() -> None:
    provider = ExtractiveAnswerProvider()

    assert provider.generate("Explain paradox", _evidence()) == provider.generate(
        "Explain paradox",
        _evidence(),
    )
