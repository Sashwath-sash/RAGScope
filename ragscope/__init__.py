"""CiteLens document processing and retrieval toolkit."""

from ragscope.chunking import ChunkConfig, chunk_document, normalize_text
from ragscope.evaluation import (
    EvaluationCase,
    RetrievalMetrics,
    aggregate_metrics,
    evaluate_results,
)
from ragscope.generation import (
    GroundedAnswer,
    GroundedAnswerService,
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
    LocalCrossEncoderReranker,
    LocalEmbeddingProvider,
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
    "GroundedAnswer",
    "GroundedAnswerService",
    "IngestedDocument",
    "LocalCrossEncoderReranker",
    "LocalEmbeddingProvider",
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
