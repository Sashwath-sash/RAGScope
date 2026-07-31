from __future__ import annotations

from dataclasses import replace

from ragscope.chunking import chunk_document
from ragscope.generation import (
    AnswerGenerationError,
    ExtractiveAnswerProvider,
    GeminiAnswerProvider,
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


class FakeGeminiClient:
    def __init__(self) -> None:
        self.model_name = ""
        self.prompt = ""
        self.models = self

    def generate_content(self, *, model, contents):
        self.model_name = model
        self.prompt = contents
        return type("Response", (), {"text": "A cited answer [1]."})()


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
    assert answer.citation_validity is None
    assert answer.citation_coverage is None


def test_extractive_provider_is_deterministic() -> None:
    provider = ExtractiveAnswerProvider()

    assert provider.generate("Explain paradox", _evidence()) == provider.generate(
        "Explain paradox",
        _evidence(),
    )


def test_gemini_provider_sends_only_question_and_retrieved_evidence() -> None:
    client = FakeGeminiClient()
    provider = GeminiAnswerProvider(
        api_key="test-key",
        client_factory=lambda api_key: client,
    )

    answer = provider.generate("What is the paradox?", _evidence()[:1])

    assert answer == "A cited answer [1]."
    assert client.model_name == "gemini-flash-latest"
    assert "QUESTION:\nWhat is the paradox?" in client.prompt
    assert "SOURCE [1]" in client.prompt
