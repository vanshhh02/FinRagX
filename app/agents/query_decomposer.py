"""
Query Decomposition Agent — breaks complex multi-hop queries into sub-queries.

Handles cases like:
  "Compare GDPR's encryption requirements with ISO 27001's access control policies"
  → Sub-query 1: "What are GDPR's encryption requirements?"
  → Sub-query 2: "What are ISO 27001's access control policies?"
  → Synthesis: Compare the two sets of results

This enables the RAG pipeline to handle complex queries that require
information from multiple documents or multiple sections.

Design: Uses a two-tier approach:
1. Rule-based decomposition for common patterns (fast, no LLM cost)
2. LLM-based decomposition for complex cases (accurate, higher cost)
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass
class DecomposedQuery:
    """Result of query decomposition."""

    original_query: str
    sub_queries: list[str]
    strategy: str  # "single", "parallel", "sequential"
    synthesis_instruction: str = ""
    was_decomposed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_query": self.original_query,
            "sub_queries": self.sub_queries,
            "strategy": self.strategy,
            "was_decomposed": self.was_decomposed,
            "num_sub_queries": len(self.sub_queries),
        }


# ------------------------------------------------------------------
# Rule-based decomposition patterns
# ------------------------------------------------------------------

_COMPARISON_PATTERN = re.compile(
    r"(?:compare|contrast|difference between|vs\.?|versus)\s+"
    r"(.+?)\s+(?:and|with|vs\.?|versus|&)\s+(.+?)(?:\?|$)",
    re.IGNORECASE,
)

_MULTI_TOPIC_PATTERN = re.compile(
    r"(?:what (?:does|do)|how (?:does|do)|explain)\s+(.+?)\s+"
    r"(?:and|also|additionally|as well as)\s+(.+?)(?:\?|$)",
    re.IGNORECASE,
)

_LIST_PATTERN = re.compile(
    r"(?:list|enumerate|what are)\s+(?:the\s+)?(?:different|various|all)\s+(.+?)(?:\?|$)",
    re.IGNORECASE,
)


def decompose_rules(query: str) -> DecomposedQuery | None:
    """
    Rule-based query decomposition for common patterns.
    Returns None if no pattern matches.
    """
    q = query.strip()

    # Pattern 1: Comparison queries
    match = _COMPARISON_PATTERN.search(q)
    if match:
        topic_a = match.group(1).strip()
        topic_b = match.group(2).strip()
        return DecomposedQuery(
            original_query=q,
            sub_queries=[
                f"What are the key aspects of {topic_a}?",
                f"What are the key aspects of {topic_b}?",
            ],
            strategy="parallel",
            synthesis_instruction=(
                f"Compare and contrast {topic_a} with {topic_b} based on the "
                f"retrieved information. Highlight similarities and differences."
            ),
            was_decomposed=True,
        )

    # Pattern 2: Multi-topic queries
    match = _MULTI_TOPIC_PATTERN.search(q)
    if match:
        topic_a = match.group(1).strip()
        topic_b = match.group(2).strip()
        return DecomposedQuery(
            original_query=q,
            sub_queries=[
                f"What about {topic_a}?",
                f"What about {topic_b}?",
            ],
            strategy="parallel",
            synthesis_instruction=(
                f"Address both {topic_a} and {topic_b} in a unified response."
            ),
            was_decomposed=True,
        )

    return None


# ------------------------------------------------------------------
# LLM-based decomposition
# ------------------------------------------------------------------

_DECOMPOSE_PROMPT = """You are a query decomposition expert for a financial/compliance document QA system.

Given a complex user query, break it into simpler sub-queries that can each be answered independently by searching a document corpus.

RULES:
- Each sub-query should be self-contained and answerable from a single document
- Maximum 4 sub-queries
- If the query is already simple enough, return it as-is with "decomposed": false
- Output ONLY valid JSON

Output format:
{{
  "decomposed": true/false,
  "sub_queries": ["sub-query 1", "sub-query 2"],
  "strategy": "parallel" or "sequential",
  "synthesis": "instruction for combining sub-answers"
}}

User query: {query}

JSON:"""


def decompose_with_llm(
    query: str, llm_fn: Callable[[str], str]
) -> DecomposedQuery:
    """LLM-based query decomposition for complex cases."""
    try:
        raw = llm_fn(_DECOMPOSE_PROMPT.format(query=query))

        # Try to parse JSON
        parsed = json.loads(raw)
        if not parsed.get("decomposed", False):
            return DecomposedQuery(
                original_query=query,
                sub_queries=[query],
                strategy="single",
                was_decomposed=False,
            )

        return DecomposedQuery(
            original_query=query,
            sub_queries=parsed.get("sub_queries", [query]),
            strategy=parsed.get("strategy", "parallel"),
            synthesis_instruction=parsed.get("synthesis", ""),
            was_decomposed=True,
        )

    except (json.JSONDecodeError, KeyError) as e:
        logger.warning("LLM decomposition failed: %s — using original query", e)
        return DecomposedQuery(
            original_query=query,
            sub_queries=[query],
            strategy="single",
            was_decomposed=False,
        )


# ------------------------------------------------------------------
# Main decomposition function
# ------------------------------------------------------------------


def decompose_query(
    query: str,
    llm_fn: Callable[[str], str] | None = None,
) -> DecomposedQuery:
    """
    Decompose a complex query into sub-queries.

    Uses rule-based decomposition first (fast, no cost),
    then falls back to LLM decomposition if available.

    Args:
        query: The user's original query.
        llm_fn: Optional LLM callable for complex decomposition.

    Returns:
        DecomposedQuery with sub-queries and synthesis strategy.
    """
    # 1. Try rule-based decomposition
    rule_result = decompose_rules(query)
    if rule_result is not None:
        logger.info(
            "Query decomposed by rules into %d sub-queries (strategy=%s)",
            len(rule_result.sub_queries),
            rule_result.strategy,
        )
        return rule_result

    # 2. Try LLM-based decomposition
    if llm_fn is not None:
        result = decompose_with_llm(query, llm_fn)
        if result.was_decomposed:
            logger.info(
                "Query decomposed by LLM into %d sub-queries (strategy=%s)",
                len(result.sub_queries),
                result.strategy,
            )
            return result

    # 3. No decomposition needed — single query
    return DecomposedQuery(
        original_query=query,
        sub_queries=[query],
        strategy="single",
        was_decomposed=False,
    )
