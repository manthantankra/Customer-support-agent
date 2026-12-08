"""Labeled evaluation dataset for Customer Support Knowledge Base retrieval."""
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class EvalSample:
    query: str
    expected_doc_id: Optional[str]  # None indicates out-of-scope / should abstain
    category: str


EVAL_DATASET: List[EvalSample] = [
    # Semantic paraphrases
    EvalSample(
        query="Can I send this product back?",
        expected_doc_id="return-policy",
        category="semantic_paraphrase",
    ),
    EvalSample(
        query="How many days do I have to return an order?",
        expected_doc_id="return-policy",
        category="semantic_paraphrase",
    ),
    EvalSample(
        query="How long does standard delivery take?",
        expected_doc_id="shipping",
        category="semantic_paraphrase",
    ),
    EvalSample(
        query="Do you offer faster delivery if I am in a hurry?",
        expected_doc_id="shipping",
        category="semantic_paraphrase",
    ),
    EvalSample(
        query="I cannot sign in to my account, I forgot my credentials.",
        expected_doc_id="password-reset",
        category="semantic_paraphrase",
    ),
    EvalSample(
        query="The box arrived crushed and the keyboard inside is broken.",
        expected_doc_id="damaged-item",
        category="semantic_paraphrase",
    ),
    # Exact keyword and value matches
    EvalSample(
        query="How much does express shipping cost? Is it 12 dollars?",
        expected_doc_id="shipping",
        category="exact_keyword",
    ),
    EvalSample(
        query="Does password reset link expire in 30 minutes?",
        expected_doc_id="password-reset",
        category="exact_keyword",
    ),
    EvalSample(
        query="Unused items 30 days of delivery refund original payment method",
        expected_doc_id="return-policy",
        category="exact_keyword",
    ),
    EvalSample(
        query="Carrier dispatch FedEx UPS USPS tracking within 24 hours",
        expected_doc_id="shipping",
        category="exact_keyword",
    ),
    # Short and vague queries
    EvalSample(
        query="broken replacement",
        expected_doc_id="damaged-item",
        category="short_query",
    ),
    EvalSample(
        query="reset security settings",
        expected_doc_id="password-reset",
        category="short_query",
    ),
    # Out of scope queries (Expected: Abstention / No Relevant Document)
    EvalSample(
        query="What is the meaning of life?",
        expected_doc_id=None,
        category="out_of_scope",
    ),
    EvalSample(
        query="Who was the 16th president of the United States?",
        expected_doc_id=None,
        category="out_of_scope",
    ),
    EvalSample(
        query="Can you write a poem about the autumn leaves?",
        expected_doc_id=None,
        category="out_of_scope",
    ),
]
