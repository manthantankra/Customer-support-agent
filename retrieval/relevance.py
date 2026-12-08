"""Relevance checking and abstention floor to prevent grounded hallucinations."""
from enum import Enum
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("relevance_floor")


class RetrievalOutcome(str, Enum):
    RELEVANT = "relevant"
    NO_RESULTS = "no_results"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"


class RelevanceChecker:
    """Evaluates candidates against calibrated threshold and decides abstention."""

    def __init__(self, threshold: float = 0.015):
        self.threshold = threshold

    def evaluate(
        self,
        candidates: List[Dict[str, Any]],
        infrastructure_error: Optional[Exception] = None,
    ) -> Tuple[RetrievalOutcome, List[Dict[str, Any]]]:
        """Check candidates and determine whether to pass grounded context or abstain."""
        if infrastructure_error is not None:
            logger.error(f"Retrieval infrastructure failure: {infrastructure_error}")
            return RetrievalOutcome.INFRASTRUCTURE_FAILURE, []

        if not candidates:
            logger.info("No candidates returned from retriever. Outcome: NO_RESULTS")
            return RetrievalOutcome.NO_RESULTS, []

        # Find top candidate score
        top_score = max(c.get("score", 0.0) for c in candidates)
        if top_score < self.threshold:
            logger.info(
                f"Top score {top_score:.4f} is below relevance threshold {self.threshold:.4f}. "
                "Triggering abstention."
            )
            return RetrievalOutcome.NO_RESULTS, []

        # Filter out candidates below threshold
        filtered = [c for c in candidates if c.get("score", 0.0) >= self.threshold]
        logger.debug(f"Passing {len(filtered)} candidate(s) above threshold {self.threshold:.4f}")
        return RetrievalOutcome.RELEVANT, filtered
