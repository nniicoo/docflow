"""
文档摄取模块。

提供文档解析、向量化和存储的核心能力。
"""

from app.ingestion.document_parser import DocumentProcessor
from app.ingestion.vector_store import EmbeddingService, RemoteEmbeddingService, QdrantStore, get_embedder

__all__ = [
    "DocumentProcessor",
    "EmbeddingService",
    "RemoteEmbeddingService",
    "QdrantStore",
    "get_embedder",
]
