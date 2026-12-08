"""Reciprocal Rank Fusion (RRF) for combining ranked dense and sparse retrieval lists."""
from typing import Any, Dict, List, Optional


class ReciprocalRankFusion:
    """Combines rankings from multiple retrieval techniques using RRF."""

    def __init__(self, k: int = 60):
        self.k = k  # Smoothing constant

    def fuse(
        self,
        dense_results: List[Dict[str, Any]],
        sparse_results: List[Dict[str, Any]],
        top_n: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Merge dense and sparse candidate lists into a single deduplicated ranking.

        Score formula:
            RRF(d) = sum(1 / (k + rank)) for rank in rankings
        """
        fused_scores: Dict[str, float] = {}
        candidate_map: Dict[str, Dict[str, Any]] = {}
        dense_ranks: Dict[str, int] = {}
        sparse_ranks: Dict[str, int] = {}

        # 1. Process Dense Rankings (1-based rank)
        for rank, item in enumerate(dense_results, start=1):
            cid = item["chunk_id"]
            dense_ranks[cid] = rank
            fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (self.k + rank))
            if cid not in candidate_map:
                candidate_map[cid] = item

        # 2. Process Sparse Rankings (1-based rank)
        for rank, item in enumerate(sparse_results, start=1):
            cid = item["chunk_id"]
            sparse_ranks[cid] = rank
            fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (self.k + rank))
            if cid not in candidate_map:
                candidate_map[cid] = item

        # 3. Sort candidates deterministically by score descending, then chunk_id ascending
        sorted_chunk_ids = sorted(
            fused_scores.keys(),
            key=lambda cid: (-fused_scores[cid], cid),
        )

        output: List[Dict[str, Any]] = []
        for cid in sorted_chunk_ids:
            item = dict(candidate_map[cid])
            item["score"] = fused_scores[cid]
            item["rrf_score"] = fused_scores[cid]
            item["dense_rank"] = dense_ranks.get(cid)
            item["sparse_rank"] = sparse_ranks.get(cid)
            output.append(item)

        if top_n is not None:
            output = output[:top_n]

        return output
