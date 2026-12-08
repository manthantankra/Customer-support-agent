"""Ingestion domain models for Customer Support Knowledge Base."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class SourceDocument:
    """Represents a raw or parsed source document."""
    document_id: str
    title: str
    content: str
    source: str
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    locale: str = "en"
    product: str = "general"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "title": self.title,
            "content": self.content,
            "source": self.source,
            "updated_at": self.updated_at,
            "locale": self.locale,
            "product": self.product,
            "metadata": self.metadata,
        }


@dataclass
class DocumentSection:
    """Represents an extracted section within a document."""
    heading: str
    level: int
    content: str
    parent_headings: List[str] = field(default_factory=list)


@dataclass
class DocumentChunk:
    """Represents a discrete retrievable chunk from a document section."""
    chunk_id: str
    document_id: str
    section: str
    text: str
    enriched_text: str  # Contextualized text used for embedding generation
    metadata: Dict[str, Any] = field(default_factory=dict)
    sequence_number: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "section": self.section,
            "text": self.text,
            "enriched_text": self.enriched_text,
            "metadata": self.metadata,
            "sequence_number": self.sequence_number,
        }
