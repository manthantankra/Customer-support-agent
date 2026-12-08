"""Embedding generation service with pluggable providers and deterministic offline support."""
from abc import ABC, abstractmethod
import hashlib
import logging
import math
import os
from typing import List, Optional
import numpy as np

logger = logging.getLogger("embeddings")


class BaseEmbeddingService(ABC):
    """Abstract base class for text embedding generation."""

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of document texts."""
        pass

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query text."""
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the vector dimensionality."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the embedding model identifier."""
        pass


class DeterministicEmbeddingService(BaseEmbeddingService):
    """Deterministic hash-based dense embedding service for offline and test operation.

    Generates stable, unit-normalized vectors across words and character 3-grams.
    Requires no external network, API keys, or GPU dependencies while preserving semantic
    similarity for keyword/token overlaps.
    """

    def __init__(self, dimension: int = 384, model_name: str = "deterministic-384"):
        self._dimension = dimension
        self._model_name = model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def _embed_text(self, text: str) -> List[float]:
        vec = np.zeros(self._dimension, dtype=np.float32)
        words = text.lower().split()
        if not words:
            return vec.tolist()

        # Generate n-grams and tokens
        tokens = list(words)
        for w in words:
            if len(w) >= 3:
                tokens.extend([w[i:i+3] for i in range(len(w) - 2)])

        for token in tokens:
            h = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
            idx = h % self._dimension
            sign = 1.0 if ((h >> 8) & 1) else -1.0
            vec[idx] += sign

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_text(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_text(text)


class GoogleGenAIEmbeddingService(BaseEmbeddingService):
    """Google Gemini embedding provider using langchain-google-genai or direct client."""

    def __init__(
        self,
        model_name: str = "models/gemini-embedding-001",
        api_key: Optional[str] = None,
        dimension: int = 768,
    ):
        self._model_name = model_name
        self._api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        self._dimension = dimension

        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            self._client = GoogleGenerativeAIEmbeddings(
                model=self._model_name,
                google_api_key=self._api_key,
                output_dimensionality=self._dimension,
            )
        except Exception as e:
            logger.warning(f"Could not initialize GoogleGenerativeAIEmbeddings: {e}")
            self._client = None

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if self._client is None:
            raise RuntimeError("GoogleGenAIEmbeddings is not properly initialized.")
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        if self._client is None:
            raise RuntimeError("GoogleGenAIEmbeddings is not properly initialized.")
        return self._client.embed_query(text)


def get_embedding_service(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    dimension: int = 384,
) -> BaseEmbeddingService:
    """Factory creating configured embedding service."""
    prov = (provider or os.getenv("EMBEDDING_PROVIDER", "deterministic")).lower()

    if prov in ("google", "google_genai", "gemini"):
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if api_key:
            try:
                return GoogleGenAIEmbeddingService(
                    model_name=model_name or "models/gemini-embedding-001",
                    api_key=api_key,
                    dimension=dimension or 768,
                )
            except Exception as e:
                logger.error(f"Failed to initialize Google GenAI embeddings: {e}. Falling back to deterministic.")

    return DeterministicEmbeddingService(dimension=dimension, model_name=model_name or "deterministic-384")
