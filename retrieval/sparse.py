"""Sparse keyword retrieval using BM25 with tokenization preserving exact SKUs and IDs."""
import logging
import re
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi
from ingestion.models import DocumentChunk

logger = logging.getLogger("sparse_retriever")

STOPWORDS = {
    "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "with",
    "is", "are", "was", "were", "it", "this", "that", "these", "those",
    "i", "you", "he", "she", "we", "they", "my", "your", "our", "their",
    "what", "where", "when", "how", "why", "who", "which", "do", "does", "did",
}


def _stem(word: str) -> str:
    """Lightweight suffix stemmer for common English inflection."""
    w = word.lower()
    for suff in ("ies", "es", "s", "ing", "ed"):
        if w.endswith(suff) and len(w) > len(suff) + 2:
            return w[:-len(suff)]
    return w


def tokenize(text: str) -> List[str]:
    """Tokenize query and chunks preserving alphanumeric identifiers, SKUs, and stem inflections."""
    if not text:
        return []

    # Preserve exact terms like FX-998231, T-10432, 10432, return-policy
    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*", text)
    cleaned = []
    for t in raw_tokens:
        lower_t = t.lower()
        if lower_t not in STOPWORDS and len(t) > 1:
            cleaned.append(lower_t)
            # Add stemmed form if different
            stemmed = _stem(lower_t)
            if stemmed != lower_t and len(stemmed) > 1:
                cleaned.append(stemmed)
            # Also append unhyphenated subparts if hyphenated
            if "-" in lower_t:
                cleaned.extend(lower_t.split("-"))
    return cleaned


class BM25Retriever:
    """BM25-based sparse keyword search index."""

    def __init__(self):
        self.chunks: List[DocumentChunk] = []
        self.corpus_tokens: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None

    def build_index(self, chunks: List[DocumentChunk]) -> None:
        """Build the BM25 index from document chunks."""
        self.chunks = list(chunks)
        # Tokenize document title, section heading, and content
        self.corpus_tokens = [
            tokenize(f"{c.metadata.get('title', '')} {c.section} {c.text}")
            for c in self.chunks
        ]
        if self.corpus_tokens and any(len(toks) > 0 for toks in self.corpus_tokens):
            self.bm25 = BM25Okapi(self.corpus_tokens)
            logger.info(f"Built BM25 index over {len(self.chunks)} chunk(s)")
        else:
            self.bm25 = None

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve top_k candidates by BM25 score."""
        if self.bm25 is None or not self.chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        scored_indices = [
            (idx, float(score)) for idx, score in enumerate(scores) if score > 0.0
        ]
        scored_indices.sort(key=lambda x: x[1], reverse=True)

        results: List[Dict[str, Any]] = []
        for idx, score in scored_indices[:top_k]:
            chunk = self.chunks[idx]
            results.append({
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "section": chunk.section,
                "text": chunk.text,
                "score": score,
                "metadata": chunk.metadata,
            })
        return results
