"""
Query router — classifies user intent and decides the retrieval strategy.

Routes queries to the appropriate pipeline:
- FACTUAL: Standard RAG retrieval + answer
- COMPARISON: Multi-document parallel retrieval + cross-doc synthesis
- SUMMARY: Broader retrieval with summarization prompt
- OUT_OF_SCOPE: Reject without retrieval (saves compute)
"""

from __future__ import annotations

import json
import logging
from enum import Enum

logger = logging.getLogger(__name__)


class QueryIntent(str, Enum):
    FACTUAL = "factual"
    COMPARISON = "comparison"
    SUMMARY = "summary"
    OUT_OF_SCOPE = "out_of_scope"


# Keywords / patterns for rule-based fast-path classification
_OOD_PATTERNS = [
    "weather", "recipe", "joke", "movie", "song", "sports score",
    "stock price today", "who won", "tell me a story",
]

_COMPARISON_PATTERNS = [
    "compare", "difference between", "vs", "versus", "how does .* differ",
    "which is better",
]

_SUMMARY_PATTERNS = [
    "summarize", "summary of", "overview of", "what are the main",
    "key points", "give me a brief",
]


def classify_query_rules(query: str) -> QueryIntent | None:
    """
    Fast-path rule-based classification.
    Returns None if no rule matches (falls through to LLM classifier).
    """
    q = query.lower().strip()

    for pattern in _OOD_PATTERNS:
        if pattern in q:
            return QueryIntent.OUT_OF_SCOPE

    for pattern in _COMPARISON_PATTERNS:
        if pattern in q:
            return QueryIntent.COMPARISON

    for pattern in _SUMMARY_PATTERNS:
        if pattern in q:
            return QueryIntent.SUMMARY

    return None


def router_prompt(query: str) -> str:
    """Build the prompt for LLM-based query classification."""
    return f"""You are a query classifier for a financial/compliance document QA system.

Classify the user query into exactly ONE of these categories:

- "factual": Asks for specific facts, articles, sections, or definitions from documents.
- "comparison": Asks to compare multiple documents, standards, or regulations.
- "summary": Asks for a summary or overview of a document or topic.
- "out_of_scope": Query is unrelated to finance, compliance, legal, or regulatory documents.

IMPORTANT: Output ONLY valid JSON. No explanations.

Output format:
{{"intent": "factual" | "comparison" | "summary" | "out_of_scope", "reason": "one line"}}

Query: {query}

JSON:"""


def classify_query(query: str, llm_fn=None) -> QueryIntent:
    """
    Classify query intent using rules first, then LLM fallback.

    Args:
        query: The user's query string.
        llm_fn: Optional LLM callable for complex classification.

    Returns:
        QueryIntent enum value.
    """
    # 1. Try rule-based fast path
    rule_result = classify_query_rules(query)
    if rule_result is not None:
        logger.info("Query classified by rules: %s", rule_result.value)
        return rule_result

    # 2. LLM-based classification (if LLM available)
    if llm_fn is not None:
        try:
            raw = llm_fn(router_prompt(query))
            parsed = json.loads(raw)
            intent = QueryIntent(parsed["intent"])
            logger.info(
                "Query classified by LLM: %s (reason: %s)",
                intent.value,
                parsed.get("reason", ""),
            )
            return intent
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.warning("LLM classification failed: %s — defaulting to FACTUAL", e)

    # 3. Default to factual (safe fallback)
    return QueryIntent.FACTUAL
