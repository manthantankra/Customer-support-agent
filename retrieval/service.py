"""Production Hybrid Retrieval Service coordinating Dense, Sparse, RRF, Rerank, and Relevance Floor."""
from dataclasses import dataclass, field
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from ingestion.pipeline import IngestionPipeline
from retrieval.config import CONFIG, RetrievalConfig
from retrieval.dense import DenseRetriever
from retrieval.embeddings import BaseEmbeddingService, get_embedding_service
from retrieval.fusion import ReciprocalRankFusion
from retrieval.query_processor import QueryProcessor
from retrieval.relevance import RelevanceChecker, RetrievalOutcome
from retrieval.reranker import CrossEncoderReranker
from retrieval.sparse import BM25Retriever
from retrieval.vector_store import BaseVectorStore, QdrantVectorStore

logger = logging.getLogger("hybrid_retrieval_service")


@dataclass
class RetrievalTelemetry:
    query: str
    dense_duration_ms: float = 0.0
    sparse_duration_ms: float = 0.0
    fusion_duration_ms: float = 0.0
    rerank_duration_ms: float = 0.0
    total_duration_ms: float = 0.0
    dense_candidate_count: int = 0
    sparse_candidate_count: int = 0
    fused_candidate_count: int = 0
    final_chunk_count: int = 0
    outcome: str = "unknown"
    abstention_triggered: bool = False


@dataclass
class RetrievalResponse:
    context: List[Tuple[str, str]]  # Format: [(document_id, text), ...] for LLM
    telemetry: RetrievalTelemetry
    outcome: RetrievalOutcome
    chunks: List[Dict[str, Any]] = field(default_factory=list)


class HybridRetrievalService:
    """Orchestrates end-to-end hybrid retrieval with structured telemetry."""

    def __init__(
        self,
        config: Optional[RetrievalConfig] = None,
        embedding_service: Optional[BaseEmbeddingService] = None,
        vector_store: Optional[BaseVectorStore] = None,
    ):
        self.config = config or CONFIG
        self.embedding_service = embedding_service or get_embedding_service(
            provider=self.config.embedding_provider,
            model_name=self.config.embedding_model,
            dimension=self.config.embedding_dimension,
        )
        self.vector_store = vector_store or QdrantVectorStore(
            collection_name=self.config.collection_name,
            vector_dim=self.embedding_service.dimension,
            url=self.config.qdrant_url or None,
            storage_path=self.config.qdrant_storage_path,
        )
        self.dense_retriever = DenseRetriever(self.vector_store, self.embedding_service, min_score=0.15)
        self.sparse_retriever = BM25Retriever()
        self.fusion = ReciprocalRankFusion(k=self.config.rrf_k)
        self.reranker = CrossEncoderReranker(
            enabled=self.config.reranker_enabled,
            model_name=self.config.reranker_model,
            fallback_policy=self.config.reranker_fallback_policy,
        )
        self.relevance_checker = RelevanceChecker(threshold=self.config.relevance_threshold)
        self.query_processor = QueryProcessor(
            enable_rewriting=self.config.enable_query_rewriting,
            enable_multi_query=self.config.enable_multi_query,
            enable_hyde=self.config.enable_hyde,
        )
        self._indexed = False

    def initialize_and_index(self, force_reindex: bool = False) -> None:
        """Run ingestion pipeline and index chunks into both dense and sparse indices."""
        from ingestion.loaders import MarkdownDocumentLoader
        pipeline = IngestionPipeline(loader=MarkdownDocumentLoader("data/my_docs"))
        chunks = pipeline.run()

        # Build BM25 index
        self.sparse_retriever.build_index(chunks)

        # Upsert dense vectors idempotently
        if force_reindex or self.vector_store.count() < len(chunks):
            logger.info("Generating embeddings and upserting into vector store...")
            texts_to_embed = [c.enriched_text for c in chunks]
            vectors = self.embedding_service.embed_documents(texts_to_embed)
            self.vector_store.upsert_chunks(chunks, vectors)

        self._indexed = True
        logger.info(f"Hybrid retrieval index ready with {len(chunks)} chunks.")

    def retrieve(self, query: str, top_k: Optional[int] = None) -> RetrievalResponse:
        """Execute full hybrid retrieval pipeline for customer query."""
        if not self._indexed:
            self.initialize_and_index()

        k = top_k or self.config.final_top_k
        telemetry = RetrievalTelemetry(query=query)
        start_total = time.perf_counter()

        infra_error: Optional[Exception] = None
        dense_results: List[Dict[str, Any]] = []
        sparse_results: List[Dict[str, Any]] = []

        # 1. Dense Retrieval (with min_score floor to avoid noise)
        try:
            t0 = time.perf_counter()
            dense_results = self.dense_retriever.search(query, top_k=self.config.dense_top_k)
            telemetry.dense_duration_ms = (time.perf_counter() - t0) * 1000
            telemetry.dense_candidate_count = len(dense_results)
        except Exception as e:
            logger.error(f"Dense retrieval error: {e}")
            infra_error = e

        # 2. Sparse (BM25) Retrieval
        try:
            t0 = time.perf_counter()
            sparse_results = self.sparse_retriever.search(query, top_k=self.config.sparse_top_k)
            telemetry.sparse_duration_ms = (time.perf_counter() - t0) * 1000
            telemetry.sparse_candidate_count = len(sparse_results)
        except Exception as e:
            logger.error(f"Sparse retrieval error: {e}")
            if infra_error is None:
                infra_error = e

        # 3. Reciprocal Rank Fusion
        t0 = time.perf_counter()
        fused_candidates = self.fusion.fuse(dense_results, sparse_results)
        telemetry.fusion_duration_ms = (time.perf_counter() - t0) * 1000
        telemetry.fused_candidate_count = len(fused_candidates)

        # 4. Cross-Encoder Reranking
        t0 = time.perf_counter()
        reranked_candidates = self.reranker.rerank(query, fused_candidates, top_n=max(k * 2, 4))
        telemetry.rerank_duration_ms = (time.perf_counter() - t0) * 1000

        # 5. Relevance Floor and Abstention Check
        outcome, final_candidates = self.relevance_checker.evaluate(
            reranked_candidates, infrastructure_error=infra_error
        )
        telemetry.outcome = outcome.value
        telemetry.abstention_triggered = (outcome == RetrievalOutcome.NO_RESULTS)

        # 6. Format context for existing LLM contract: [(doc_id, text), ...]
        selected_chunks = final_candidates[:k]
        telemetry.final_chunk_count = len(selected_chunks)
        telemetry.total_duration_ms = (time.perf_counter() - start_total) * 1000

        context: List[Tuple[str, str]] = [
            (c.get("document_id", "unknown"), c.get("text", ""))
            for c in selected_chunks
        ]

        logger.info(
            f"Retrieval complete: outcome={outcome.value}, final_chunks={len(context)}, "
            f"total_time={telemetry.total_duration_ms:.2f}ms"
        )

        return RetrievalResponse(
            context=context,
            telemetry=telemetry,
            outcome=outcome,
            chunks=selected_chunks,
        )


# Global singleton instance
_GLOBAL_SERVICE: Optional[HybridRetrievalService] = None


def get_retrieval_service(force_reinit: bool = False) -> HybridRetrievalService:
    global _GLOBAL_SERVICE
    if _GLOBAL_SERVICE is None or force_reinit:
        _GLOBAL_SERVICE = HybridRetrievalService()
        _GLOBAL_SERVICE.initialize_and_index(force_reindex=force_reinit)
    return _GLOBAL_SERVICE
