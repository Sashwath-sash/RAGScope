"""Shared immutable data structures for the RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PageText:
    """Text extracted from one source page."""

    document_name: str
    page_number: int
    text: str

    def __post_init__(self) -> None:
        if not self.document_name.strip():
            raise ValueError("document_name cannot be blank")
        if self.page_number < 1:
            raise ValueError("page_number must be one-based")
        if not self.text.strip():
            raise ValueError("page text cannot be blank")


@dataclass(frozen=True, slots=True)
class IngestedDocument:
    """A validated document with stable identity and page-aware text."""

    document_id: str
    name: str
    media_type: str
    byte_size: int
    pages: tuple[PageText, ...]

    def __post_init__(self) -> None:
        if not self.document_id:
            raise ValueError("document_id cannot be blank")
        if self.byte_size < 1:
            raise ValueError("byte_size must be positive")
        if not self.pages:
            raise ValueError("an ingested document requires at least one page")


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable passage with enough metadata to create a citation."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    index: int
    text: str
    start_word: int
    end_word: int
    end_page_number: int | None = None

    def __post_init__(self) -> None:
        if not self.chunk_id:
            raise ValueError("chunk_id cannot be blank")
        if self.page_number < 1:
            raise ValueError("page_number must be one-based")
        if self.end_page_number is not None and self.end_page_number < self.page_number:
            raise ValueError("end_page_number cannot precede page_number")
        if self.index < 0:
            raise ValueError("chunk index cannot be negative")
        if self.start_word < 0 or self.end_word <= self.start_word:
            raise ValueError("invalid chunk word range")
        if not self.text.strip():
            raise ValueError("chunk text cannot be blank")

    @property
    def word_count(self) -> int:
        """Return the number of whitespace-delimited words in the chunk."""

        return self.end_word - self.start_word

    @property
    def citation_label(self) -> str:
        """Return a compact label suitable for answer citations."""

        end_page = self.end_page_number or self.page_number
        if end_page == self.page_number:
            return f"{self.document_name}, page {self.page_number}"
        return f"{self.document_name}, pages {self.page_number}-{end_page}"
