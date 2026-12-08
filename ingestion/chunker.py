"""Section-based chunking with configurable size, overlap, and contextual enrichment."""
import re
from typing import List, Optional
from ingestion.models import DocumentChunk, DocumentSection, SourceDocument
from ingestion.parsers import StructureAwareParser


class ContextualEnricher:
    """Prepends non-invasive hierarchical context to chunks for embedding generation."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def enrich(self, doc: SourceDocument, section: DocumentSection, chunk_text: str) -> str:
        """Create enriched embedding text while preserving original text intact."""
        if not self.enabled:
            return chunk_text

        context_prefix = (
            f"[Document: {doc.title} | Category: {doc.product} | Section: {section.heading}] "
        )
        return f"{context_prefix}{chunk_text}"


class SectionChunker:
    """Splits structured sections into semantic chunks preserving sentence boundaries."""

    def __init__(
        self,
        max_chunk_size: int = 500,
        chunk_overlap: int = 50,
        enricher: Optional[ContextualEnricher] = None,
    ):
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        self.enricher = enricher or ContextualEnricher(enabled=False)
        self.parser = StructureAwareParser()

    def chunk_document(self, doc: SourceDocument) -> List[DocumentChunk]:
        """Convert a document into section-based chunks."""
        sections = self.parser.parse(doc.content)
        chunks: List[DocumentChunk] = []
        seq = 0

        for sec in sections:
            section_chunks = self._chunk_section(doc, sec, seq)
            chunks.extend(section_chunks)
            seq += len(section_chunks)

        return chunks

    def _chunk_section(
        self, doc: SourceDocument, section: DocumentSection, start_seq: int
    ) -> List[DocumentChunk]:
        content = section.content.strip()
        if not content:
            return []

        # If section fits within max size, return as a single semantic chunk
        if len(content) <= self.max_chunk_size:
            chunk_id = f"{doc.document_id}-{self._slugify(section.heading)}-{start_seq:03d}"
            enriched = self.enricher.enrich(doc, section, content)
            return [DocumentChunk(
                chunk_id=chunk_id,
                document_id=doc.document_id,
                section=section.heading,
                text=content,
                enriched_text=enriched,
                metadata={
                    "title": doc.title,
                    "source": doc.source,
                    "locale": doc.locale,
                    "product": doc.product,
                    "heading": section.heading,
                },
                sequence_number=start_seq,
            )]

        # If section is larger than max size, split preserving sentence boundaries
        sentences = re.split(r"(?<=[.!?])\s+", content)
        chunks: List[DocumentChunk] = []
        current_sentences: List[str] = []
        current_len = 0
        seq = start_seq

        for s in sentences:
            s_len = len(s)
            if current_len + s_len > self.max_chunk_size and current_sentences:
                chunk_text = " ".join(current_sentences).strip()
                chunk_id = f"{doc.document_id}-{self._slugify(section.heading)}-{seq:03d}"
                enriched = self.enricher.enrich(doc, section, chunk_text)
                chunks.append(DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=doc.document_id,
                    section=section.heading,
                    text=chunk_text,
                    enriched_text=enriched,
                    metadata={
                        "title": doc.title,
                        "source": doc.source,
                        "locale": doc.locale,
                        "product": doc.product,
                        "heading": section.heading,
                    },
                    sequence_number=seq,
                ))
                seq += 1

                # Overlap handling
                if self.chunk_overlap > 0:
                    current_sentences = [current_sentences[-1], s]
                    current_len = len(current_sentences[0]) + s_len + 1
                else:
                    current_sentences = [s]
                    current_len = s_len
            else:
                current_sentences.append(s)
                current_len += s_len + 1

        if current_sentences:
            chunk_text = " ".join(current_sentences).strip()
            chunk_id = f"{doc.document_id}-{self._slugify(section.heading)}-{seq:03d}"
            enriched = self.enricher.enrich(doc, section, chunk_text)
            chunks.append(DocumentChunk(
                chunk_id=chunk_id,
                document_id=doc.document_id,
                section=section.heading,
                text=chunk_text,
                enriched_text=enriched,
                metadata={
                    "title": doc.title,
                    "source": doc.source,
                    "locale": doc.locale,
                    "product": doc.product,
                    "heading": section.heading,
                },
                sequence_number=seq,
            ))

        return chunks

    @staticmethod
    def _slugify(text: str) -> str:
        s = re.sub(r"[^\w\s-]", "", text).strip().lower()
        return re.sub(r"[-\s]+", "-", s) or "sec"
