"""Deterministic, citation-friendly text chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ragscope.models import Chunk, IngestedDocument

_BROKEN_HYPHEN = re.compile(r"(?<=\w)-\s*\n\s*(?=\w)")
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    """Controls word-based chunk sizes and overlap."""

    size: int = 220
    overlap: int = 40
    min_tail_words: int = 30

    def __post_init__(self) -> None:
        if self.size < 20:
            raise ValueError("chunk size must be at least 20 words")
        if self.overlap < 0:
            raise ValueError("chunk overlap cannot be negative")
        if self.overlap >= self.size:
            raise ValueError("chunk overlap must be smaller than chunk size")
        if self.min_tail_words < 1 or self.min_tail_words >= self.size:
            raise ValueError("min_tail_words must be between 1 and chunk size")


def normalize_text(text: str) -> str:
    """Join PDF line wraps and collapse repeated whitespace."""

    dehyphenated = _BROKEN_HYPHEN.sub("", text)
    return _WHITESPACE.sub(" ", dehyphenated).strip()


def chunk_document(
    document: IngestedDocument,
    config: ChunkConfig | None = None,
) -> tuple[Chunk, ...]:
    """Split every page into overlapping chunks with stable identifiers."""

    selected = config or ChunkConfig()
    chunks: list[Chunk] = []

    for page in document.pages:
        words = normalize_text(page.text).split()
        page_ranges = _page_word_ranges(len(words), selected)
        for start_word, end_word in page_ranges:
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=(
                        f"{document.document_id[:12]}-p{page.page_number}-"
                        f"c{index:04d}"
                    ),
                    document_id=document.document_id,
                    document_name=document.name,
                    page_number=page.page_number,
                    index=index,
                    text=" ".join(words[start_word:end_word]),
                    start_word=start_word,
                    end_word=end_word,
                )
            )

    if not chunks:
        raise ValueError("the document produced no chunks")
    return tuple(chunks)


def _page_word_ranges(
    word_count: int,
    config: ChunkConfig,
) -> tuple[tuple[int, int], ...]:
    if word_count == 0:
        return ()
    if word_count <= config.size:
        return ((0, word_count),)

    step = config.size - config.overlap
    ranges: list[tuple[int, int]] = []
    start = 0

    while start < word_count:
        end = min(start + config.size, word_count)
        remaining = word_count - end

        if remaining and remaining < config.min_tail_words:
            end = word_count

        ranges.append((start, end))
        if end == word_count:
            break
        start += step

    return tuple(ranges)
