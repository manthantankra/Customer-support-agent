"""Cross-encoder reranking stage evaluating question and candidate chunks together."""
from abc import ABC, abstractmethod
import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("reranker")


class BaseReranker(ABC):
    """Abstract interface for candidate rerankers."""

    @abstractmethod
    def rerank(
        self, query: str, candidates: List[Dict[str, Any]], top_n: int = 2
    ) -> List[Dict[str, Any]]:
        """Rerank candidates and return top_n with updated scores."""
        pass


class CrossEncoderReranker(BaseReranker):
    """Cross-encoder reranker with explicit fallback policy."""

    def __init__(
        self,
        enabled: bool = True,
        model_name: str = "cross-encoder-light",
        fallback_policy: str = "preserve_rrf_rank",
    ):
        self.enabled = enabled
        self.model_name = model_name
        self.fallback_policy = fallback_policy  # "preserve_rrf_rank" | "raise"

    def _score_pair(self, query: str, text: str) -> float:
        """Lightweight token interaction scoring function for cross-evaluation."""
        from retrieval.sparse import tokenize
        q_tokens = set(tokenize(query))
        t_tokens = set(tokenize(text))
        if not q_tokens or not t_tokens:
            return 0.0

        overlap = q_tokens.intersection(t_tokens)
        if not overlap:
            return 0.0

        coverage = len(overlap) / len(q_tokens)
        density = len(overlap) / len(t_tokens)
        phrase_bonus = 0.3 if query.lower().strip("?.! ") in text.lower() else 0.0
        return float(coverage * 0.6 + density * 0.2 + phrase_bonus * 0.2)

    def rerank(
        self, query: str, candidates: List[Dict[str, Any]], top_n: int = 2
    ) -> List[Dict[str, Any]]:
        if not self.enabled or not candidates:
            return candidates[:top_n]

        try:
            start_time = time.perf_counter()
            reranked = []
            for item in candidates:
                item_copy = dict(item)
                text = item_copy.get("text", "")
                cross_score = self._score_pair(query, text)
                orig_score = item_copy.get("score", 0.0)

                item_copy["cross_score"] = cross_score
                item_copy["original_score"] = orig_score
                # If cross-token evaluation detects strong keyword alignment, boost it;
                # otherwise preserve the underlying RRF/dense ranking
                if cross_score > 0.0:
                    item_copy["score"] = cross_score * 0.4 + orig_score * 0.6
                else:
                    item_copy["score"] = orig_score
                reranked.append(item_copy)

            # Sort by new combined score descending, then chunk_id ascending
            reranked.sort(key=lambda x: (-x["score"], x.get("chunk_id", "")))
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.debug(f"Reranked {len(candidates)} candidates in {elapsed_ms:.2f}ms")
            return reranked[:top_n]

        except Exception as e:
            logger.error(f"Reranking failure: {e}. Policy: {self.fallback_policy}")
            if self.fallback_policy == "raise":
                raise
            # Fallback policy: preserve existing RRF ordering and attach fallback flag
            for c in candidates:
                c["rerank_fallback"] = True
            return candidates[:top_n]
