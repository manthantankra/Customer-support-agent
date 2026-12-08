"""Query enhancement layer: rewriting, multi-query expansion, and HyDE."""
import logging
from typing import List, Optional

logger = logging.getLogger("query_processor")


class QueryProcessor:
    """Optional query-time enhancement controlled by explicit feature flags."""

    def __init__(
        self,
        enable_rewriting: bool = False,
        enable_multi_query: bool = False,
        enable_hyde: bool = False,
        model=None,
    ):
        self.enable_rewriting = enable_rewriting
        self.enable_multi_query = enable_multi_query
        self.enable_hyde = enable_hyde
        self.model = model

    def process_query(self, query: str) -> List[str]:
        """Return list of search queries.

        By default, returns [query] without extra LLM latency or ungrounded artifacts.
        """
        clean_q = query.strip()
        if not clean_q:
            return []

        queries = [clean_q]

        if self.enable_rewriting and self.model is not None:
            try:
                rewritten = self._rewrite(clean_q)
                if rewritten and rewritten != clean_q:
                    queries.append(rewritten)
            except Exception as e:
                logger.warning(f"Query rewriting failed: {e}")

        if self.enable_multi_query and self.model is not None:
            try:
                alternatives = self._generate_alternatives(clean_q)
                queries.extend(alternatives)
            except Exception as e:
                logger.warning(f"Multi-query expansion failed: {e}")

        # Deduplicate preserving order
        seen = set()
        deduped = []
        for q in queries:
            if q.lower() not in seen:
                seen.add(q.lower())
                deduped.append(q)

        return deduped

    def generate_hyde(self, query: str) -> Optional[str]:
        """Generate hypothetical document text to aid embedding search."""
        if not self.enable_hyde or self.model is None:
            return None
        try:
            prompt = (
                f"Write a brief 1-2 sentence hypothetical customer support help center answer "
                f"to this question: {query}"
            )
            resp = self.model.invoke(prompt)
            return (getattr(resp, "content", "") or "").strip()
        except Exception as e:
            logger.warning(f"HyDE generation failed: {e}")
            return None

    def _rewrite(self, query: str) -> str:
        prompt = f"Rewrite this customer support question into a clear search query: {query}"
        resp = self.model.invoke(prompt)
        return (getattr(resp, "content", "") or "").strip()

    def _generate_alternatives(self, query: str) -> List[str]:
        prompt = f"Provide 2 alternative search phrasings for: {query}. One per line."
        resp = self.model.invoke(prompt)
        text = getattr(resp, "content", "") or ""
        return [line.strip("- *").strip() for line in text.splitlines() if line.strip()]
