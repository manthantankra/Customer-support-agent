"""Vector storage abstraction and persistent Qdrant implementation."""
from abc import ABC, abstractmethod
import atexit
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from ingestion.models import DocumentChunk

logger = logging.getLogger("vector_store")


class BaseVectorStore(ABC):
    """Abstract interface for vector database operations."""

    @abstractmethod
    def upsert_chunks(self, chunks: List[DocumentChunk], vectors: List[List[float]]) -> None:
        """Upsert document chunks and their dense embeddings idempotently."""
        pass

    @abstractmethod
    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search vector collection by cosine similarity."""
        pass

    @abstractmethod
    def delete_by_document_id(self, document_id: str) -> None:
        """Remove all chunks associated with a document ID."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Return total number of vectors in collection."""
        pass

    def close(self) -> None:
        """Release underlying resources."""
        pass


class QdrantVectorStore(BaseVectorStore):
    """Qdrant-backed persistent vector store.

    Supports:
    - Embedded disk storage (`path="./data/qdrant_storage"`) for zero-dependency local runs and tests.
    - Remote service (`url="http://localhost:6333"`) when connecting to Docker container.
    - Idempotent upserting using deterministic UUIDs derived from chunk IDs.
    """

    def __init__(
        self,
        collection_name: str = "customer_support_kb",
        vector_dim: int = 384,
        url: Optional[str] = None,
        storage_path: Optional[str] = None,
    ):
        self.collection_name = collection_name
        self.vector_dim = vector_dim

        if url:
            logger.info(f"Connecting to remote Qdrant at {url}")
            self.client = QdrantClient(url=url)
        else:
            path = storage_path or "./data/qdrant_storage"
            Path(path).mkdir(parents=True, exist_ok=True)
            logger.info(f"Initializing embedded persistent Qdrant at {path}")
            self.client = QdrantClient(path=path)

        atexit.register(self.close)
        self._ensure_collection()

    def close(self) -> None:
        """Close client gracefully to prevent __del__ interpreter shutdown warnings."""
        if hasattr(self, "client") and self.client is not None:
            try:
                self.client.close()
            except Exception:
                pass

    def _ensure_collection(self) -> None:
        """Ensure collection exists with appropriate HNSW and cosine distance settings."""
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in collections:
            logger.info(f"Creating Qdrant collection '{self.collection_name}' (dim={self.vector_dim})")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=self.vector_dim,
                    distance=qmodels.Distance.COSINE,
                ),
            )

    @staticmethod
    def _chunk_id_to_uuid(chunk_id: str) -> str:
        """Derive deterministic UUID5 from chunk string ID for idempotency."""
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))

    def upsert_chunks(self, chunks: List[DocumentChunk], vectors: List[List[float]]) -> None:
        if not chunks:
            return

        points = []
        for chunk, vec in zip(chunks, vectors):
            point_id = self._chunk_id_to_uuid(chunk.chunk_id)
            payload = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "section": chunk.section,
                "text": chunk.text,
                "enriched_text": chunk.enriched_text,
                "sequence_number": chunk.sequence_number,
                **chunk.metadata,
            }
            points.append(qmodels.PointStruct(
                id=point_id,
                vector=vec,
                payload=payload,
            ))

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        logger.info(f"Upserted {len(points)} vector(s) into '{self.collection_name}'")

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        q_filter = None
        if filter_dict:
            must_conditions = [
                qmodels.FieldCondition(key=k, match=qmodels.MatchValue(value=v))
                for k, v in filter_dict.items()
            ]
            q_filter = qmodels.Filter(must=must_conditions)

        # Search with score_threshold
        try:
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                score_threshold=score_threshold,
                query_filter=q_filter,
                with_payload=True,
            ).points
        except AttributeError:
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
                score_threshold=score_threshold,
                query_filter=q_filter,
                with_payload=True,
            )

        output: List[Dict[str, Any]] = []
        for r in results:
            payload = r.payload or {}
            score_val = float(r.score)
            if score_threshold is not None and score_val < score_threshold:
                continue
            output.append({
                "chunk_id": payload.get("chunk_id"),
                "document_id": payload.get("document_id"),
                "section": payload.get("section"),
                "text": payload.get("text"),
                "enriched_text": payload.get("enriched_text"),
                "score": score_val,
                "metadata": payload,
            })
        return output

    def delete_by_document_id(self, document_id: str) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[qmodels.FieldCondition(key="document_id", match=qmodels.MatchValue(value=document_id))]
                )
            ),
        )

    def count(self) -> int:
        return self.client.count(collection_name=self.collection_name).count
