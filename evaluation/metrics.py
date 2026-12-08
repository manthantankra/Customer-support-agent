"""Evaluation metrics calculation: Recall@K, Precision@K, MRR, and Latency."""
from typing import List, Optional


def recall_at_k(retrieved_doc_ids: List[str], expected_doc_id: Optional[str], k: int) -> float:
    """Calculate Recall@K. For out-of-scope (expected=None), 1.0 if abstained (empty), else 0.0."""
    top_k = retrieved_doc_ids[:k]
    if expected_doc_id is None:
        return 1.0 if not top_k else 0.0
    return 1.0 if expected_doc_id in top_k else 0.0


def precision_at_k(retrieved_doc_ids: List[str], expected_doc_id: Optional[str], k: int) -> float:
    """Calculate Precision@K."""
    top_k = retrieved_doc_ids[:k]
    if expected_doc_id is None:
        return 1.0 if not top_k else 0.0
    if not top_k:
        return 0.0
    matches = sum(1 for d in top_k if d == expected_doc_id)
    return matches / k


def mean_reciprocal_rank(retrieved_doc_ids: List[str], expected_doc_id: Optional[str]) -> float:
    """Calculate Reciprocal Rank (RR)."""
    if expected_doc_id is None:
        return 1.0 if not retrieved_doc_ids else 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id == expected_doc_id:
            return 1.0 / rank
    return 0.0
