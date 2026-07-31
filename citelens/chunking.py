"""Deterministic, citation-friendly text chunking."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from citelens.models import Chunk, IngestedDocument

_BROKEN_HYPHEN = re.compile(r"(?<=\w)-\s*\n\s*(?=\w)")
_FOOTNOTE_AT_SENTENCE_END = re.compile(
    r"(?<=[A-Za-z])([.!?])\d{1,2}[ \t]*\n[ \t]*(?=[A-Z])"
)
_MARKDOWN_HEADING = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t]*$")
_NUMBERED_HEADING = re.compile(
    r"(?m)^[ \t]*(\d+(?:\.\d+)+)[ \t]*\n[ \t]*([^\n.!?]{3,100})[ \t]*(?=\n|$)"
)
_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"\S+")
_SENTENCE_END = re.compile(r"""[.!?]["'’”)\]]*$""")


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
    """Normalize PDF typography, join line wraps, and collapse whitespace."""

    compatible = unicodedata.normalize("NFKC", text)
    compatible = compatible.replace("\u00a0", " ")
    dehyphenated = _BROKEN_HYPHEN.sub("", compatible)
    dehyphenated = _FOOTNOTE_AT_SENTENCE_END.sub(r"\1 ", dehyphenated)
    dehyphenated = _MARKDOWN_HEADING.sub(
        lambda match: f"{match.group(1).rstrip('.!?') }.",
        dehyphenated,
    )
    dehyphenated = _NUMBERED_HEADING.sub(
        lambda match: f"{match.group(1)} {match.group(2).strip()}.",
        dehyphenated,
    )
    return _WHITESPACE.sub(" ", dehyphenated).strip()


def chunk_document(
    document: IngestedDocument,
    config: ChunkConfig | None = None,
) -> tuple[Chunk, ...]:
    """Split every page into overlapping chunks with stable identifiers."""

    selected = config or ChunkConfig()
    words: list[str] = []
    word_pages: list[int] = []
    for page in document.pages:
        page_words = normalize_text(page.text).split()
        words.extend(page_words)
        word_pages.extend([page.page_number] * len(page_words))

    sentence_ends = {
        index + 1
        for index, word in enumerate(words)
        if _SENTENCE_END.search(word)
    }
    ranges = _natural_word_ranges(len(words), sentence_ends, selected)
    chunks: list[Chunk] = []
    for index, (start_word, end_word) in enumerate(ranges):
        start_page = word_pages[start_word]
        end_page = word_pages[end_word - 1]
        page_marker = (
            f"p{start_page}" if start_page == end_page else f"p{start_page}-{end_page}"
        )
        chunks.append(
            Chunk(
                chunk_id=f"{document.document_id[:12]}-{page_marker}-c{index:04d}",
                document_id=document.document_id,
                document_name=document.name,
                page_number=start_page,
                end_page_number=end_page,
                index=index,
                text=" ".join(words[start_word:end_word]),
                start_word=start_word,
                end_word=end_word,
            )
        )

    if not chunks:
        raise ValueError("the document produced no chunks")
    return tuple(chunks)


def _natural_word_ranges(
    word_count: int,
    sentence_ends: set[int],
    config: ChunkConfig,
) -> tuple[tuple[int, int], ...]:
    if word_count == 0:
        return ()
    if word_count <= config.size:
        return ((0, word_count),)

    ranges: list[tuple[int, int]] = []
    start = 0

    while start < word_count:
        target_end = min(start + config.size, word_count)
        end = _best_sentence_end(start, target_end, sentence_ends, config.size)
        remaining = word_count - end

        if remaining and remaining < config.min_tail_words:
            end = word_count

        ranges.append((start, end))
        if end == word_count:
            break
        target_start = max(start + 1, end - config.overlap)
        natural_starts = [
            boundary
            for boundary in sentence_ends
            if start < boundary <= target_start
        ]
        start = max(natural_starts, default=target_start)

    return tuple(ranges)


def _best_sentence_end(
    start: int,
    target_end: int,
    sentence_ends: set[int],
    chunk_size: int,
) -> int:
    """Prefer a complete sentence near the target without producing tiny chunks."""

    if target_end - start < chunk_size:
        return target_end
    earliest = start + max(1, int(chunk_size * 0.7))
    candidates = [
        boundary for boundary in sentence_ends if earliest <= boundary <= target_end
    ]
    return max(candidates, default=target_end)
