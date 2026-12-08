"""Hybrid Knowledge Base and Retriever for Customer Support Agent.

Uses structure-aware section chunking, dense vector retrieval (Qdrant),
sparse keyword retrieval (BM25), Reciprocal Rank Fusion (RRF), cross-encoder
reranking, and calibrated relevance threshold abstention.
"""
from typing import List, Optional, Tuple
import logging

from retrieval.service import RetrievalResponse, get_retrieval_service
from retrieval.relevance import RetrievalOutcome

logger = logging.getLogger("kb")

# Backward-compatible baseline dictionary for legacy tests
KB = {
    "return-policy": (
        "Returns are accepted within 30 days of delivery for unused items. "
        "Refunds are issued to the original payment method within 5 business days."
    ),
    "shipping": (
        "Standard shipping takes 3 to 5 business days. Express shipping takes 1 to 2 "
        "business days and costs 12 dollars."
    ),
    "password-reset": (
        "To reset your password, open Settings, choose Security, then Reset "
        "Password. A reset link is emailed to you and expires in 30 minutes."
    ),
    "damaged-item": (
        "If an item arrives damaged, we replace it free of charge. A support "
        "ticket routes it to the fulfillment team."
    ),
}

STOPWORDS = {
    "what", "is", "the", "of", "a", "an", "to", "how", "do", "i", "my", "where",
    "when", "why", "you", "your", "are", "for", "and", "in", "on", "it", "this",
    "that", "need", "want", "me", "can", "with", "about", "please", "there",
}


def _content_words(text: str):
    """Legacy word overlap helper preserved for baseline comparisons."""
    return {
        w for w in text.lower().replace("?", " ").replace("-", " ").split()
        if w not in STOPWORDS and len(w) > 1
    }


def retrieve_rich(question: str, k: int = 2) -> RetrievalResponse:
    """Execute hybrid retrieval returning full response with telemetry and outcome."""
    try:
        service = get_retrieval_service()
        return service.retrieve(question, top_k=k)
    except Exception as e:
        logger.error(f"Hybrid retrieval service error: {e}. Falling back to baseline.")
        # Fallback to legacy keyword overlap if service throws unexpected error
        scored = []
        q = _content_words(question)
        for doc_id, text in KB.items():
            overlap = len(q & _content_words(doc_id + " " + text))
            if overlap:
                scored.append((overlap, doc_id, text))
        scored.sort(reverse=True)
        ctx = [(doc_id, text) for _, doc_id, text in scored[:k]]
        from retrieval.service import RetrievalTelemetry
        return RetrievalResponse(
            context=ctx,
            telemetry=RetrievalTelemetry(query=question, outcome="fallback"),
            outcome=RetrievalOutcome.RELEVANT if ctx else RetrievalOutcome.NO_RESULTS,
        )


def retrieve(question: str, k: int = 2) -> List[Tuple[str, str]]:
    """Hybrid retriever interface preserving [(doc_id, text), ...] signature.

    If question fails relevance floor or abstention is triggered, returns []
    so downstream guardrails cleanly escalate without hallucinations.
    """
    response = retrieve_rich(question, k=k)
    if response.outcome == RetrievalOutcome.NO_RESULTS:
        return []
    return response.context
