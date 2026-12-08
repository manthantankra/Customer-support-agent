"""Dense semantic retrieval using embeddings and vector store."""
import logging
from typing import Any, Dict, List, Optional
from retrieval.embeddings import BaseEmbeddingService
from retrieval.vector_store import BaseVectorStore

logger = logging.getLogger("dense_retriever")


class DenseRetriever:
    """Semantic vector search retriever with calibrated minimum score floor."""

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedding_service: BaseEmbeddingService,
        min_score: float = 0.15,
    ):
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.min_score = min_score

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Generate query embedding and search vector store."""
        if not query.strip():
            return []

        threshold = score_threshold if score_threshold is not None else self.min_score
        query_vec = self.embedding_service.embed_query(query)
        candidates = self.vector_store.search(
            query_vector=query_vec,
            top_k=top_k,
            score_threshold=threshold,
            filter_dict=filter_dict,
        )
        return candidates
