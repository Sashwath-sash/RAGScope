"""CiteLens document processing and retrieval toolkit."""

from citelens.chunking import ChunkConfig, chunk_document, normalize_text
from citelens.evaluation import (
    EvaluationCase,
    RetrievalMetrics,
    aggregate_metrics,
    evaluate_results,
)
from citelens.generation import (
    GroundedAnswer,
    GroundedAnswerService,
)
from citelens.ingestion import (
    EmptyDocumentError,
    ExtractionError,
    UnsupportedFileTypeError,
    extract_document,
    extract_path,
)
from citelens.models import Chunk, IngestedDocument, PageText
from citelens.retrieval import (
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
