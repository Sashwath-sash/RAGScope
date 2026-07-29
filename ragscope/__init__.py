"""RAGScope's document processing and retrieval toolkit."""

from ragscope.chunking import ChunkConfig, chunk_document, normalize_text
from ragscope.evaluation import (
    EvaluationCase,
    RetrievalMetrics,
    aggregate_metrics,
    evaluate_results,
)
from ragscope.ingestion import (
    EmptyDocumentError,
    ExtractionError,
    UnsupportedFileTypeError,
    extract_document,
    extract_path,
)
from ragscope.models import Chunk, IngestedDocument, PageText
from ragscope.retrieval import (
    OpenAIEmbeddingProvider,
    RetrievalEngine,
    RetrievalMethod,
    RetrievalResult,
    RetrievalRun,
)

__all__ = [
    "Chunk",
    "ChunkConfig",
    "EmptyDocumentError",
    "EvaluationCase",
    "ExtractionError",
    "IngestedDocument",
    "OpenAIEmbeddingProvider",
    "PageText",
    "RetrievalEngine",
    "RetrievalMethod",
    "RetrievalMetrics",
    "RetrievalResult",
    "RetrievalRun",
    "UnsupportedFileTypeError",
    "aggregate_metrics",
    "chunk_document",
    "evaluate_results",
    "extract_document",
    "extract_path",
    "normalize_text",
]
