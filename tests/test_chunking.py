from __future__ import annotations

import pytest

from ragscope.chunking import ChunkConfig, chunk_document, normalize_text
from ragscope.ingestion import extract_document


def _numbered_words(count: int) -> str:
    return " ".join(f"word{index}" for index in range(count))


def test_normalizes_pdf_line_wraps_and_whitespace() -> None:
    text = "retriev-\nal   ﬁnding\u00a0uses evidence"

    assert normalize_text(text) == "retrieval finding uses evidence"


def test_turns_a_numbered_pdf_heading_into_a_sentence_boundary() -> None:
    text = "2.1\nLogical impossibility: the paradox\nAlthough this is the first sentence."

    assert normalize_text(text) == (
        "2.1 Logical impossibility: the paradox. Although this is the first sentence."
    )


def test_removes_a_pdf_footnote_marker_attached_to_a_sentence() -> None:
    text = "The assumption is necessary.3\nBoth positions remain possible."

    assert normalize_text(text) == (
        "The assumption is necessary. Both positions remain possible."
    )


def test_turns_markdown_headings_into_sentence_boundaries() -> None:
    text = "# Eclipse science\n## Safe observation\nThe Moon casts a shadow."

    assert normalize_text(text) == "Eclipse science. Safe observation. The Moon casts a shadow."


def test_creates_overlapping_chunks() -> None:
    document = extract_document("notes.txt", _numbered_words(100).encode())
    config = ChunkConfig(size=40, overlap=10, min_tail_words=5)

    chunks = chunk_document(document, config)

    assert [(chunk.start_word, chunk.end_word) for chunk in chunks] == [
        (0, 40),
        (30, 70),
        (60, 100),
    ]
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]


def test_absorbs_a_tiny_tail_into_the_last_chunk() -> None:
    document = extract_document("notes.txt", _numbered_words(74).encode())
    config = ChunkConfig(size=40, overlap=10, min_tail_words=10)

    chunks = chunk_document(document, config)

    assert [(chunk.start_word, chunk.end_word) for chunk in chunks] == [
        (0, 40),
        (30, 74),
    ]


def test_chunks_remain_page_aware() -> None:
    document = extract_document("short.txt", b"one two three four")

    (chunk,) = chunk_document(document)

    assert chunk.page_number == 1
    assert chunk.citation_label == "short.txt, page 1"
    assert chunk.word_count == 4
    assert chunk.chunk_id.startswith(document.document_id[:12])


def test_prefers_sentence_boundaries_and_can_span_pages() -> None:
    pymupdf = pytest.importorskip("pymupdf")
    pdf = pymupdf.open()
    first = pdf.new_page()
    first.insert_text(
        (72, 72),
        "First complete sentence contains enough useful words for a natural boundary. "
        "Continued thought",
    )
    second = pdf.new_page()
    second.insert_text(
        (72, 72),
        "finishes here with evidence and supporting details. "
        "Final sentence contains several additional useful words for retrieval.",
    )
    document = extract_document("paper.pdf", pdf.tobytes())
    pdf.close()

    chunks = chunk_document(
        document,
        ChunkConfig(size=20, overlap=3, min_tail_words=4),
    )

    assert chunks[0].text.endswith("details.")
    assert chunks[0].end_page_number == 2


@pytest.mark.parametrize(
    ("size", "overlap", "tail"),
    [
        (10, 0, 2),
        (40, -1, 2),
        (40, 40, 2),
        (40, 5, 40),
    ],
)
def test_rejects_invalid_chunk_configuration(
    size: int,
    overlap: int,
    tail: int,
) -> None:
    with pytest.raises(ValueError):
        ChunkConfig(size=size, overlap=overlap, min_tail_words=tail)
