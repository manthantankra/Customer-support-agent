"""Structure-aware Markdown and text parser preserving hierarchy, lists, and tables."""
import re
from typing import List
from ingestion.models import DocumentSection


class StructureAwareParser:
    """Parses markdown content preserving header hierarchy and structural blocks."""

    HEADING_REGEX = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

    def parse(self, text: str) -> List[DocumentSection]:
        """Split text into structural sections based on markdown headings."""
        lines = text.splitlines()
        sections: List[DocumentSection] = []

        current_heading = "General"
        current_level = 1
        current_content_lines: List[str] = []
        heading_stack: List[str] = []

        for line in lines:
            heading_match = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
            if heading_match:
                # Flush existing accumulated section if not empty
                content_str = "\n".join(current_content_lines).strip()
                if content_str:
                    sections.append(DocumentSection(
                        heading=current_heading,
                        level=current_level,
                        content=content_str,
                        parent_headings=list(heading_stack),
                    ))
                    current_content_lines = []

                hashes, title = heading_match.groups()
                level = len(hashes)
                title = title.strip()

                # Adjust hierarchy stack
                if level <= len(heading_stack):
                    heading_stack = heading_stack[:level - 1]
                if current_heading and current_heading != "General" and current_heading not in heading_stack:
                    heading_stack.append(current_heading)

                current_heading = title
                current_level = level
            else:
                current_content_lines.append(line)

        # Flush final section
        content_str = "\n".join(current_content_lines).strip()
        if content_str:
            sections.append(DocumentSection(
                heading=current_heading,
                level=current_level,
                content=content_str,
                parent_headings=list(heading_stack),
            ))

        # Fallback if no headings were present
        if not sections and text.strip():
            sections.append(DocumentSection(
                heading="Overview",
                level=1,
                content=text.strip(),
                parent_headings=[],
            ))

        return sections
