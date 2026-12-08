"""Retrieval package initialization."""
from retrieval.config import CONFIG, RetrievalConfig
from retrieval.embeddings import BaseEmbeddingService, DeterministicEmbeddingService, GoogleGenAIEmbeddingService, get_embedding_service
from retrieval.vector_store import BaseVectorStore, QdrantVectorStore
from retrieval.dense import DenseRetriever
from retrieval.sparse import BM25Retriever
from retrieval.fusion import ReciprocalRankFusion
from retrieval.reranker import BaseReranker, CrossEncoderReranker
from retrieval.relevance import RelevanceChecker, RetrievalOutcome
from retrieval.query_processor import QueryProcessor
from retrieval.service import HybridRetrievalService, RetrievalResponse, RetrievalTelemetry, get_retrieval_service

__all__ = [
    "CONFIG",
    "RetrievalConfig",
    "BaseEmbeddingService",
    "DeterministicEmbeddingService",
    "GoogleGenAIEmbeddingService",
    "get_embedding_service",
    "BaseVectorStore",
    "QdrantVectorStore",
    "DenseRetriever",
    "BM25Retriever",
    "ReciprocalRankFusion",
    "BaseReranker",
    "CrossEncoderReranker",
    "RelevanceChecker",
    "RetrievalOutcome",
    "QueryProcessor",
    "HybridRetrievalService",
    "RetrievalResponse",
    "RetrievalTelemetry",
    "get_retrieval_service",
]
