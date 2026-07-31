"""Validated, page-aware ingestion for CiteLens source documents."""

from __future__ import annotations

import hashlib
from pathlib import Path

from citelens.models import IngestedDocument, PageText

MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024
SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}
MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


class IngestionError(ValueError):
    """Base class for errors that can be shown safely to an end user."""


class UnsupportedFileTypeError(IngestionError):
    """Raised when a file type is not supported."""


class EmptyDocumentError(IngestionError):
    """Raised when a file is empty or contains no extractable text."""


class ExtractionError(IngestionError):
    """Raised when a supported document cannot be parsed."""


def extract_document(
    filename: str,
    payload: bytes,
    *,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> IngestedDocument:
    """Validate and extract a PDF, text, or Markdown document.

    The function accepts bytes so it can be used directly with a Streamlit
    upload without first writing untrusted content to disk.
    """

    safe_name = Path(filename).name.strip()
    if not safe_name:
        raise UnsupportedFileTypeError("The uploaded file must have a name.")

    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{suffix or 'none'}'. Use one of: {supported}."
        )

    if not payload:
        raise EmptyDocumentError("The uploaded document is empty.")
    if len(payload) > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        raise IngestionError(f"The document exceeds the {limit_mb:g} MB size limit.")

    if suffix == ".pdf":
        pages = _extract_pdf(safe_name, payload)
    else:
        pages = _extract_text(safe_name, payload)

    document_id = hashlib.sha256(payload).hexdigest()
    return IngestedDocument(
        document_id=document_id,
        name=safe_name,
        media_type=MEDIA_TYPES[suffix],
        byte_size=len(payload),
        pages=pages,
    )


def extract_path(path: str | Path) -> IngestedDocument:
    """Extract a local document using the same validation as uploaded files."""

    resolved = Path(path)
    return extract_document(resolved.name, resolved.read_bytes())


def _extract_text(filename: str, payload: bytes) -> tuple[PageText, ...]:
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExtractionError(
            "Text and Markdown files must use UTF-8 encoding."
        ) from exc

    if not text.strip():
        raise EmptyDocumentError("The document contains no readable text.")

    return (PageText(document_name=filename, page_number=1, text=text),)


def _extract_pdf(filename: str, payload: bytes) -> tuple[PageText, ...]:
    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover - dependency/setup error
        raise ExtractionError(
            "PDF support is unavailable because PyMuPDF is not installed."
        ) from exc

    try:
        with pymupdf.open(stream=payload, filetype="pdf") as document:
            pages = tuple(
                PageText(
                    document_name=filename,
                    page_number=page_number,
                    text=text,
                )
                for page_number, page in enumerate(document, start=1)
                if (text := page.get_text("text").strip())
            )
    except (RuntimeError, ValueError) as exc:
        raise ExtractionError(
            "The PDF could not be read. It may be damaged, encrypted, or unsupported."
        ) from exc

    if not pages:
        raise EmptyDocumentError(
            "The PDF contains no extractable text. Scanned PDFs require OCR."
        )
    return pages
