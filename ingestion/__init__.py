"""Ingestion package initialization."""
from ingestion.models import SourceDocument, DocumentChunk, DocumentSection
from ingestion.loaders import BaseDocumentLoader, InMemoryKBLoader, MarkdownDocumentLoader
from ingestion.parsers import StructureAwareParser
from ingestion.chunker import SectionChunker, ContextualEnricher
from ingestion.pipeline import IngestionPipeline

__all__ = [
    "SourceDocument",
    "DocumentChunk",
    "DocumentSection",
    "BaseDocumentLoader",
    "InMemoryKBLoader",
    "MarkdownDocumentLoader",
    "StructureAwareParser",
    "SectionChunker",
    "ContextualEnricher",
    "IngestionPipeline",
]
