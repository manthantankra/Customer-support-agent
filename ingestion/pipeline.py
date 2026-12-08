"""End-to-end ingestion pipeline coordinating loading, chunking, and indexing."""
import logging
from typing import List, Optional
from ingestion.chunker import ContextualEnricher, SectionChunker
from ingestion.loaders import BaseDocumentLoader, InMemoryKBLoader
from ingestion.models import DocumentChunk, SourceDocument

logger = logging.getLogger("ingestion_pipeline")


class IngestionPipeline:
    """Manages document ingestion, chunking, and dispatch to indexers."""

    def __init__(
        self,
        loader: Optional[BaseDocumentLoader] = None,
        chunker: Optional[SectionChunker] = None,
    ):
        self.loader = loader or InMemoryKBLoader()
        self.chunker = chunker or SectionChunker(
            max_chunk_size=500,
            chunk_overlap=50,
            enricher=ContextualEnricher(enabled=True),
        )

    def run(self) -> List[DocumentChunk]:
        """Execute loading and chunking. Returns discrete chunks ready for indexing."""
        documents: List[SourceDocument] = self.loader.load()
        logger.info(f"Loaded {len(documents)} source document(s)")

        all_chunks: List[DocumentChunk] = []
        for doc in documents:
            chunks = self.chunker.chunk_document(doc)
            all_chunks.extend(chunks)

        logger.info(f"Generated {len(all_chunks)} chunks across {len(documents)} document(s)")
        return all_chunks
