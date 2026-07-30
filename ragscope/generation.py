"""Grounded answer generation with citation validation and an offline fallback."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

from ragscope.retrieval import RetrievalResult, tokenize

_CITATION = re.compile(r"\[(\d+)]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_SUFFICIENT_QUERY_COVERAGE = 0.65
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "do",
    "does",
    "explain",
    "for",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "the",
    "that",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
}
_REFUSAL = (
    "I could not find enough supporting evidence in this document to answer "
    "that question reliably."
)


class AnswerGenerationError(RuntimeError):
    """Raised when a generator cannot produce a valid grounded answer."""


class AnswerProvider(Protocol):
    """Interface implemented by local answer-generation backends."""

    model_name: str

    def generate(self, question: str, evidence: Sequence[RetrievalResult]) -> str:
        """Generate an answer that cites evidence using [1], [2], ... markers."""


@dataclass(frozen=True, slots=True)
class AnswerCitation:
    """One citation used by a grounded answer."""

    number: int
    chunk_id: str
    label: str
    text: str


@dataclass(frozen=True, slots=True)
class GroundedAnswer:
    """A generated or extractive answer plus auditable citation diagnostics."""

    question: str
    text: str
    citations: tuple[AnswerCitation, ...]
    model_name: str
    mode: str
    latency_ms: float
    refused: bool
    citation_validity: float
    citation_coverage: float
    warning: str | None = None


class OllamaAnswerProvider:
    """Generate grounded answers through a locally running Ollama server."""

    def __init__(
        self,
        *,
        model_name: str = "qwen2.5:1.5b",
        endpoint: str = "http://127.0.0.1:11434/api/chat",
        timeout_seconds: int = 90,
    ) -> None:
        self.model_name = model_name
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds

    def generate(self, question: str, evidence: Sequence[RetrievalResult]) -> str:
        context = "\n\n".join(
            (
                f"[{number}] {result.chunk.citation_label}\n"
                f"{result.chunk.text}"
            )
            for number, result in enumerate(evidence, start=1)
        )
        payload = {
            "model": self.model_name,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Answer only from the supplied evidence. Cite every factual "
                        "claim with source markers such as [1] or [2]. If the "
                        "evidence is insufficient, say exactly: "
                        f"{_REFUSAL}"
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nEvidence:\n{context}",
                },
            ],
            "options": {"temperature": 0.1},
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout_seconds,
            ) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (OSError, TimeoutError, urllib.error.URLError, json.JSONDecodeError) as exc:
            raise AnswerGenerationError(
                "Ollama is unavailable or the configured local model is not installed."
            ) from exc

        answer = str(body.get("message", {}).get("content", "")).strip()
        if not answer:
            raise AnswerGenerationError("Ollama returned an empty answer.")
        return answer


class ExtractiveAnswerProvider:
    """Create a concise, fully grounded answer without requiring an LLM."""

    model_name = "deterministic evidence synthesizer"

    def generate(self, question: str, evidence: Sequence[RetrievalResult]) -> str:
        query_terms = set(tokenize(question)) - _STOPWORDS
        candidates: list[tuple[float, int, str]] = []
        for source_number, result in enumerate(evidence, start=1):
            for sentence in _SENTENCE.split(result.chunk.text):
                cleaned = sentence.strip()
                words = tokenize(cleaned)
                if len(words) < 7 or len(words) > 75:
                    continue
                overlap = len(query_terms & set(words))
                score = overlap * 4 + (1 / source_number)
                candidates.append((score, source_number, cleaned))

        ordered = sorted(
            candidates,
            key=lambda item: (-item[0], item[1], item[2]),
        )
        selected: list[tuple[int, str]] = []
        seen: list[set[str]] = []
        used_sources: set[int] = set()
        covered_query_terms: set[str] = set()
        for require_new_source in (True, False):
            for _, source_number, sentence in ordered:
                if require_new_source and source_number in used_sources:
                    continue
                tokens = set(tokenize(sentence))
                if any(_jaccard(tokens, existing) > 0.65 for existing in seen):
                    continue
                selected.append((source_number, sentence))
                used_sources.add(source_number)
                seen.append(tokens)
                covered_query_terms.update(query_terms & tokens)
                coverage = (
                    len(covered_query_terms) / len(query_terms)
                    if query_terms
                    else 0.0
                )
                if coverage >= _SUFFICIENT_QUERY_COVERAGE:
                    break
                if len(selected) == 3:
                    break
            if len(selected) == 3 or (
                query_terms
                and len(covered_query_terms) / len(query_terms)
                >= _SUFFICIENT_QUERY_COVERAGE
            ):
                break

        if not selected:
            return _REFUSAL
        return " ".join(
            f"{sentence.rstrip('.!?')} [{source_number}]."
            for source_number, sentence in selected
        )


class GroundedAnswerService:
    """Use a local LLM when present and always retain a grounded fallback."""

    def __init__(
        self,
        *,
        primary: AnswerProvider | None = None,
        fallback: AnswerProvider | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback or ExtractiveAnswerProvider()

    def answer(
        self,
        question: str,
        evidence: Sequence[RetrievalResult],
    ) -> GroundedAnswer:
        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("question cannot be blank")
        started = perf_counter()
        if not evidence:
            return _build_answer(
                normalized_question,
                _REFUSAL,
                evidence,
                model_name="no model",
                mode="refusal",
                latency_ms=(perf_counter() - started) * 1_000,
            )

        warning: str | None = None
        if self.primary is not None:
            try:
                generated = self.primary.generate(normalized_question, evidence)
                _require_valid_citations(generated, len(evidence))
                return _build_answer(
                    normalized_question,
                    generated,
                    evidence,
                    model_name=self.primary.model_name,
                    mode="local LLM",
                    latency_ms=(perf_counter() - started) * 1_000,
                )
            except AnswerGenerationError as exc:
                warning = str(exc)

        generated = self.fallback.generate(normalized_question, evidence)
        return _build_answer(
            normalized_question,
            generated,
            evidence,
            model_name=self.fallback.model_name,
            mode="extractive fallback",
            latency_ms=(perf_counter() - started) * 1_000,
            warning=warning,
        )


def _require_valid_citations(text: str, evidence_count: int) -> None:
    citation_numbers = [int(number) for number in _CITATION.findall(text)]
    if _REFUSAL in text:
        return
    if not citation_numbers:
        raise AnswerGenerationError("The local model produced an uncited answer.")
    if any(number < 1 or number > evidence_count for number in citation_numbers):
        raise AnswerGenerationError("The local model produced an invalid citation.")


def _build_answer(
    question: str,
    text: str,
    evidence: Sequence[RetrievalResult],
    *,
    model_name: str,
    mode: str,
    latency_ms: float,
    warning: str | None = None,
) -> GroundedAnswer:
    referenced = sorted({int(number) for number in _CITATION.findall(text)})
    valid = [number for number in referenced if 1 <= number <= len(evidence)]
    citations = tuple(
        AnswerCitation(
            number=number,
            chunk_id=evidence[number - 1].chunk.chunk_id,
            label=evidence[number - 1].chunk.citation_label,
            text=evidence[number - 1].chunk.text,
        )
        for number in valid
    )
    sentences = [part for part in _SENTENCE.split(text) if part.strip()]
    supported = sum(bool(_CITATION.search(sentence)) for sentence in sentences)
    validity = len(valid) / len(referenced) if referenced else float(_REFUSAL in text)
    coverage = supported / len(sentences) if sentences else 0.0
    return GroundedAnswer(
        question=question,
        text=text,
        citations=citations,
        model_name=model_name,
        mode=mode,
        latency_ms=latency_ms,
        refused=_REFUSAL in text,
        citation_validity=validity,
        citation_coverage=coverage,
        warning=warning,
    )


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0
