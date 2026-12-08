"""Document loaders for Knowledge Base sources."""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List
from ingestion.models import SourceDocument


class BaseDocumentLoader(ABC):
    """Abstract base class for document loaders."""

    @abstractmethod
    def load(self) -> List[SourceDocument]:
        """Load and return documents."""
        pass


class InMemoryKBLoader(BaseDocumentLoader):
    """Loads default support documents from the baseline knowledge base."""

    DEFAULT_KB_DOCS = [
        {
            "document_id": "return-policy",
            "title": "Return and Refund Policy",
            "content": (
                "# Return Policy\n\n"
                "## Eligibility\n"
                "Returns are accepted within 30 days of delivery for unused items in original packaging. "
                "Items that show signs of misuse or wear cannot be accepted for refund.\n\n"
                "## Refund Processing\n"
                "Refunds are issued to the original payment method within 5 business days after inspection. "
                "For high-value items or cancellation requests, support requests must be escalated to a specialist."
            ),
            "source": "kb/return-policy.md",
            "product": "orders",
        },
        {
            "document_id": "shipping",
            "title": "Shipping Methods and Delivery Timelines",
            "content": (
                "# Shipping Information\n\n"
                "## Delivery Timelines\n"
                "Standard shipping takes 3 to 5 business days across all contiguous states. "
                "Express shipping takes 1 to 2 business days and costs 12 dollars.\n\n"
                "## Carriers and Tracking\n"
                "Shipments are dispatched via FedEx, UPS, or USPS. Tracking information is updated within 24 hours of dispatch."
            ),
            "source": "kb/shipping.md",
            "product": "fulfillment",
        },
        {
            "document_id": "password-reset",
            "title": "Account Security and Password Reset",
            "content": (
                "# Account Security\n\n"
                "## Resetting Your Password\n"
                "To reset your password, open Settings, choose Security, then Reset Password. "
                "A secure reset link is emailed to your registered address and expires in 30 minutes.\n\n"
                "## Troubleshooting\n"
                "If you do not receive the email, check your spam folder or verify your account email address."
            ),
            "source": "kb/password-reset.md",
            "product": "account",
        },
        {
            "document_id": "damaged-item",
            "title": "Damaged or Defective Items Protocol",
            "content": (
                "# Damaged Item Policy\n\n"
                "## Replacements\n"
                "If an item arrives damaged or defective, we replace it free of charge. "
                "A support ticket routes the request directly to the fulfillment and warehouse team.\n\n"
                "## Documentation\n"
                "Please retain photos of the outer box and damaged contents to assist with carrier claims."
            ),
            "source": "kb/damaged-item.md",
            "product": "fulfillment",
        },
    ]

    def load(self) -> List[SourceDocument]:
        return [
            SourceDocument(
                document_id=d["document_id"],
                title=d["title"],
                content=d["content"],
                source=d["source"],
                product=d.get("product", "general"),
            )
            for d in self.DEFAULT_KB_DOCS
        ]


class MarkdownDocumentLoader(BaseDocumentLoader):
    """Loads documents from a directory containing markdown files."""

    def __init__(self, directory_path: str):
        self.directory_path = Path(directory_path)

    def load(self) -> List[SourceDocument]:
        documents: List[SourceDocument] = []
        if not self.directory_path.exists():
            return documents

        for file_path in self.directory_path.glob("**/*.md"):
            try:
                content = file_path.read_text(encoding="utf-8")
                doc_id = file_path.stem
                title = doc_id.replace("-", " ").title()
                # Check for first heading
                for line in content.splitlines():
                    if line.startswith("# "):
                        title = line.replace("# ", "").strip()
                        break
                documents.append(SourceDocument(
                    document_id=doc_id,
                    title=title,
                    content=content,
                    source=str(file_path),
                ))
            except Exception:
                continue
        return documents
