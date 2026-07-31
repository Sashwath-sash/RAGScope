from __future__ import annotations

import pytest

from citelens.ingestion import (
    EmptyDocumentError,
    ExtractionError,
    IngestionError,
    UnsupportedFileTypeError,
    extract_document,
)


def test_extracts_utf8_text_and_sanitizes_filename() -> None:
    document = extract_document("../unsafe/notes.txt", b"\xef\xbb\xbfHello, CiteLens!")

    assert document.name == "notes.txt"
    assert document.media_type == "text/plain"
    assert document.pages[0].page_number == 1
    assert document.pages[0].text == "Hello, CiteLens!"
    assert len(document.document_id) == 64


def test_extracts_markdown() -> None:
    document = extract_document("guide.MD", b"# Guide\n\nGrounded answers.")

    assert document.media_type == "text/markdown"
    assert "Grounded answers" in document.pages[0].text


def test_rejects_unsupported_type() -> None:
    with pytest.raises(UnsupportedFileTypeError, match="Unsupported"):
        extract_document("table.csv", b"a,b\n1,2")


def test_rejects_empty_and_whitespace_documents() -> None:
    with pytest.raises(EmptyDocumentError, match="empty"):
        extract_document("empty.txt", b"")

    with pytest.raises(EmptyDocumentError, match="readable text"):
        extract_document("blank.md", b" \n\t ")


def test_rejects_non_utf8_text() -> None:
    with pytest.raises(ExtractionError, match="UTF-8"):
        extract_document("legacy.txt", b"\xff\xfe\x00")


def test_enforces_size_limit() -> None:
    with pytest.raises(IngestionError, match="size limit"):
        extract_document("large.txt", b"12345", max_size_bytes=4)


def test_extracts_pdf_pages() -> None:
    pymupdf = pytest.importorskip("pymupdf")
    pdf = pymupdf.open()
    first = pdf.new_page()
    first.insert_text((72, 72), "First page evidence")
    second = pdf.new_page()
    second.insert_text((72, 72), "Second page evidence")
    payload = pdf.tobytes()
    pdf.close()

    document = extract_document("evidence.pdf", payload)

    assert [page.page_number for page in document.pages] == [1, 2]
    assert "First page evidence" in document.pages[0].text
    assert "Second page evidence" in document.pages[1].text
