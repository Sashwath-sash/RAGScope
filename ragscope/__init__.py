"""RAGScope's document processing and retrieval toolkit."""

from ragscope.chunking import ChunkConfig, chunk_document, normalize_text
from ragscope.ingestion import (
    EmptyDocumentError,
    ExtractionError,
    UnsupportedFileTypeError,
    extract_document,
    extract_path,
)
from ragscope.models import Chunk, IngestedDocument, PageText

__all__ = [
    "Chunk",
    "ChunkConfig",
    "EmptyDocumentError",
    "ExtractionError",
    "IngestedDocument",
    "PageText",
    "UnsupportedFileTypeError",
    "chunk_document",
    "extract_document",
    "extract_path",
    "normalize_text",
]
