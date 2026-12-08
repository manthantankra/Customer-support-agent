"""CLI evaluation suite comparing BM25 only, Dense only, Hybrid, and Hybrid+Rerank."""
import time
from typing import Any, Dict, List

from evaluation.dataset import EVAL_DATASET, EvalSample
from evaluation.metrics import mean_reciprocal_rank, precision_at_k, recall_at_k
from retrieval.service import get_retrieval_service


def evaluate_pipeline(mode: str, samples: List[EvalSample]) -> Dict[str, float]:
    service = get_retrieval_service()
    total_samples = len(samples)

    recalls_1 = []
    recalls_3 = []
    precisions_1 = []
    mrrs = []
    latencies_ms = []

    for s in samples:
        t0 = time.perf_counter()

        retrieved_doc_ids: List[str] = []

        if mode == "bm25_only":
            candidates = service.sparse_retriever.search(s.query, top_k=5)
            retrieved_doc_ids = [c["document_id"] for c in candidates]
        elif mode == "dense_only":
            candidates = service.dense_retriever.search(s.query, top_k=5)
            retrieved_doc_ids = [c["document_id"] for c in candidates]
        elif mode == "hybrid_rrf":
            dense = service.dense_retriever.search(s.query, top_k=5)
            sparse = service.sparse_retriever.search(s.query, top_k=5)
            fused = service.fusion.fuse(dense, sparse, top_n=5)
            retrieved_doc_ids = [c["document_id"] for c in fused]
        elif mode == "hybrid_rerank":
            resp = service.retrieve(s.query, top_k=3)
            retrieved_doc_ids = [doc_id for doc_id, _ in resp.context]
        else:
            raise ValueError(f"Unknown mode: {mode}")

        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        recalls_1.append(recall_at_k(retrieved_doc_ids, s.expected_doc_id, k=1))
        recalls_3.append(recall_at_k(retrieved_doc_ids, s.expected_doc_id, k=3))
        precisions_1.append(precision_at_k(retrieved_doc_ids, s.expected_doc_id, k=1))
        mrrs.append(mean_reciprocal_rank(retrieved_doc_ids, s.expected_doc_id))

    return {
        "recall@1": sum(recalls_1) / total_samples,
        "recall@3": sum(recalls_3) / total_samples,
        "precision@1": sum(precisions_1) / total_samples,
        "mrr": sum(mrrs) / total_samples,
        "avg_latency_ms": sum(latencies_ms) / total_samples,
    }


def main():
    print("=" * 80)
    print("  CUSTOMER SUPPORT AGENT: RETRIEVAL PIPELINE EVALUATION BENCHMARK")
    print(f"  Dataset Size: {len(EVAL_DATASET)} queries (including out-of-scope abstention)")
    print("=" * 80)

    modes = [
        ("BM25 Only", "bm25_only"),
        ("Dense Only", "dense_only"),
        ("Hybrid (RRF)", "hybrid_rrf"),
        ("Hybrid + Cross-Encoder Rerank", "hybrid_rerank"),
    ]

    results = {}
    for label, mode_key in modes:
        metrics = evaluate_pipeline(mode_key, EVAL_DATASET)
        results[label] = metrics

    # Print formatted comparison table
    header = f"{'Retrieval Strategy':<32} | {'Recall@1':<9} | {'Recall@3':<9} | {'Precision@1':<11} | {'MRR':<7} | {'Latency':<9}"
    print(header)
    print("-" * len(header))
    for label, m in results.items():
        row = (
            f"{label:<32} | "
            f"{m['recall@1'] * 100:>7.1f}% | "
            f"{m['recall@3'] * 100:>7.1f}% | "
            f"{m['precision@1'] * 100:>9.1f}% | "
            f"{m['mrr']:>7.3f} | "
            f"{m['avg_latency_ms']:>6.2f} ms"
        )
        print(row)
    print("=" * 80)


if __name__ == "__main__":
    main()
