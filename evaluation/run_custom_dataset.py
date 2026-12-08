"""Evaluate the hybrid retrieval pipeline against the uploaded customer_support_retrieval_test_dataset."""
import csv
from dataclasses import replace
from pathlib import Path
import time
from typing import Dict, List, Optional

from evaluation.dataset import EvalSample
from evaluation.metrics import mean_reciprocal_rank, precision_at_k, recall_at_k
from ingestion.chunker import ContextualEnricher, SectionChunker
from ingestion.loaders import MarkdownDocumentLoader
from ingestion.models import SourceDocument
from ingestion.pipeline import IngestionPipeline
from retrieval.config import CONFIG
from retrieval.service import HybridRetrievalService

DATASET_DIR = Path("data/customer_support_retrieval_test_dataset")
QUERIES_CSV = DATASET_DIR / "retrieval_test_queries.csv"


class KBMarkdownLoader(MarkdownDocumentLoader):
    """Loads KB markdown documents while skipping the dataset README."""

    def load(self) -> List[SourceDocument]:
        docs = super().load()
        return [d for d in docs if d.document_id.lower() != "readme"]


def load_csv_samples(csv_path: Path) -> List[EvalSample]:
    """Load EvalSample entries from retrieval_test_queries.csv."""
    samples: List[EvalSample] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            src = row["expected_source"].strip()
            expected_doc_id: Optional[str] = None if src == "NO_ANSWER" else Path(src).stem
            category = "out_of_scope" if expected_doc_id is None else "in_scope"
            samples.append(
                EvalSample(
                    query=row["query"].strip(),
                    expected_doc_id=expected_doc_id,
                    category=category,
                )
            )
    return samples


def build_service_for_dataset() -> HybridRetrievalService:
    """Initialize HybridRetrievalService against the extracted dataset."""
    config = replace(CONFIG, collection_name="customer_support_test_dataset")
    service = HybridRetrievalService(config=config)

    pipeline = IngestionPipeline(
        loader=KBMarkdownLoader(str(DATASET_DIR)),
        chunker=SectionChunker(
            max_chunk_size=500,
            chunk_overlap=50,
            enricher=ContextualEnricher(enabled=config.enable_contextual_enrichment),
        ),
    )
    chunks = pipeline.run()
    service.sparse_retriever.build_index(chunks)

    if service.vector_store.count() < len(chunks):
        vectors = service.embedding_service.embed_documents([c.enriched_text for c in chunks])
        service.vector_store.upsert_chunks(chunks, vectors)

    service._indexed = True
    return service


def evaluate_mode(service: HybridRetrievalService, mode: str, samples: List[EvalSample]) -> Dict[str, float]:
    """Run one retrieval strategy over all samples and compute metrics."""
    recalls_1, recalls_3, precisions_1, mrrs, latencies_ms = [], [], [], [], []
    oos_correct, oos_total = 0, 0

    for s in samples:
        t0 = time.perf_counter()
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

        latencies_ms.append((time.perf_counter() - t0) * 1000)
        recalls_1.append(recall_at_k(retrieved_doc_ids, s.expected_doc_id, k=1))
        recalls_3.append(recall_at_k(retrieved_doc_ids, s.expected_doc_id, k=3))
        precisions_1.append(precision_at_k(retrieved_doc_ids, s.expected_doc_id, k=1))
        mrrs.append(mean_reciprocal_rank(retrieved_doc_ids, s.expected_doc_id))

        if s.expected_doc_id is None:
            oos_total += 1
            if not retrieved_doc_ids:
                oos_correct += 1

    n = len(samples)
    return {
        "recall@1": sum(recalls_1) / n,
        "recall@3": sum(recalls_3) / n,
        "precision@1": sum(precisions_1) / n,
        "mrr": sum(mrrs) / n,
        "abstention_acc": (oos_correct / oos_total) if oos_total else 0.0,
        "avg_latency_ms": sum(latencies_ms) / n,
    }


def main():
    samples = load_csv_samples(QUERIES_CSV)
    service = build_service_for_dataset()

    print("=" * 94)
    print("  CUSTOM DATASET RETRIEVAL EVALUATION (customer_support_retrieval_test_dataset)")
    print(f"  Documents: {len(KBMarkdownLoader(str(DATASET_DIR)).load())} | Queries: {len(samples)}")
    print("=" * 94)

    modes = [
        ("BM25 Only", "bm25_only"),
        ("Dense Only", "dense_only"),
        ("Hybrid (RRF)", "hybrid_rrf"),
        ("Hybrid + Cross-Encoder Rerank", "hybrid_rerank"),
    ]

    header = (
        f"{'Retrieval Strategy':<32} | {'Recall@1':<8} | {'Recall@3':<8} | "
        f"{'Prec@1':<7} | {'MRR':<6} | {'Abstain':<7} | {'Latency':<9}"
    )
    print(header)
    print("-" * len(header))

    for label, mode_key in modes:
        m = evaluate_mode(service, mode_key, samples)
        print(
            f"{label:<32} | "
            f"{m['recall@1'] * 100:>6.1f}% | "
            f"{m['recall@3'] * 100:>6.1f}% | "
            f"{m['precision@1'] * 100:>5.1f}% | "
            f"{m['mrr']:>6.3f} | "
            f"{m['abstention_acc'] * 100:>5.1f}% | "
            f"{m['avg_latency_ms']:>6.2f} ms"
        )
    print("=" * 94)


if __name__ == "__main__":
    main()
