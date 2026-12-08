"""Centralized configuration for Hybrid Retrieval and Ingestion."""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class RetrievalConfig:
    # Embedding Configuration
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "deterministic")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "deterministic-384")
    embedding_dimension: int = int(os.getenv("EMBEDDING_DIMENSION", "384"))

    # Vector Store Configuration
    vector_store_type: str = os.getenv("VECTOR_STORE_TYPE", "qdrant")
    qdrant_url: str = os.getenv("QDRANT_URL", "")  # Empty string defaults to local persistent disk
    qdrant_storage_path: str = os.getenv("QDRANT_STORAGE_PATH", "./data/qdrant_storage")
    collection_name: str = os.getenv("COLLECTION_NAME", "customer_support_kb")

    # Retrieval Candidate Limits
    dense_top_k: int = int(os.getenv("DENSE_TOP_K", "10"))
    sparse_top_k: int = int(os.getenv("SPARSE_TOP_K", "10"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    final_top_k: int = int(os.getenv("FINAL_TOP_K", "2"))

    # Reranking Configuration
    reranker_enabled: bool = os.getenv("RERANKER_ENABLED", "true").lower() in ("true", "1", "yes")
    reranker_provider: str = os.getenv("RERANKER_PROVIDER", "cross_encoder")
    reranker_model: str = os.getenv("RERANKER_MODEL", "ms-marco-mini")
    reranker_fallback_policy: str = os.getenv("RERANKER_FALLBACK_POLICY", "preserve_rrf_rank")  # preserve_rrf_rank | raise

    # Relevance Threshold and Abstention
    relevance_threshold: float = float(os.getenv("RELEVANCE_THRESHOLD", "0.015"))  # Calibrated for RRF / Cross-Encoder

    # Query Enhancement Flags
    enable_query_rewriting: bool = os.getenv("ENABLE_QUERY_REWRITING", "false").lower() in ("true", "1", "yes")
    enable_multi_query: bool = os.getenv("ENABLE_MULTI_QUERY", "false").lower() in ("true", "1", "yes")
    enable_hyde: bool = os.getenv("ENABLE_HYDE", "false").lower() in ("true", "1", "yes")
    enable_contextual_enrichment: bool = os.getenv("ENABLE_CONTEXTUAL_ENRICHMENT", "true").lower() in ("true", "1", "yes")


# Singleton instance
CONFIG = RetrievalConfig()
