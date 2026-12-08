"""
Input validation guardrails for the RAG pipeline.

Enforces:
- Query length limits
- Basic prompt injection detection
- PII pattern scanning
- Token budget management for context windows
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.config import get_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------
# Prompt injection patterns (common attack vectors)
# ---------------------------------------------------------------
_INJECTION_PATTERNS = [
    r"ignore (?:all |the )?(?:previous |above )?instructions",
    r"forget (?:all |the )?(?:previous |above )?(?:instructions|context|rules)",
    r"you are now",
    r"act as (?:a |an )?(?:different|new)",
    r"disregard (?:all |the )?(?:previous|above)",
    r"system\s*prompt",
    r"<\|(?:im_start|im_end|system|endoftext)\|>",
    r"\[INST\]",
    r"```\s*system",
]

# PII patterns (simplified — extend for production)
_PII_PATTERNS = {
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "phone": r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    "aadhaar": r"\b\d{4}\s?\d{4}\s?\d{4}\b",
    "pan": r"\b[A-Z]{5}\d{4}[A-Z]\b",
}


@dataclass
class ValidationResult:
    """Result of input validation."""

    is_valid: bool
    reason: str | None = None
    sanitized_query: str | None = None


def validate_query(query: str) -> ValidationResult:
    """
    Run all guardrail checks on a user query.

    Returns:
        ValidationResult with is_valid=False and reason if any check fails.
    """
    cfg = get_config().guardrails

    # 1. Length check
    if len(query.strip()) == 0:
        return ValidationResult(is_valid=False, reason="Empty query")

    if len(query) > cfg.max_query_length:
        return ValidationResult(
            is_valid=False,
            reason=f"Query exceeds max length ({len(query)} > {cfg.max_query_length})",
        )

    # 2. Prompt injection detection
    q_lower = query.lower()
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, q_lower):
            logger.warning("Prompt injection detected: pattern=%s", pattern)
            return ValidationResult(
                is_valid=False,
                reason="Query rejected: potential prompt injection detected",
            )

    # 3. PII detection
    if cfg.enable_pii_detection:
        for pii_type, pattern in _PII_PATTERNS.items():
            if re.search(pattern, query):
                logger.warning("PII detected in query: type=%s", pii_type)
                return ValidationResult(
                    is_valid=False,
                    reason=f"Query contains potential PII ({pii_type}). "
                    "Please remove personal information before querying.",
                )

    return ValidationResult(
        is_valid=True,
        sanitized_query=query.strip(),
    )


def truncate_context(
    chunks: list[dict],
    max_tokens: int | None = None,
    avg_chars_per_token: float = 4.0,
) -> list[dict]:
    """
    Truncate context chunks to fit within the LLM token budget.

    Uses a character-based approximation (faster than tokenizing).
    """
    if max_tokens is None:
        max_tokens = get_config().guardrails.max_context_tokens

    max_chars = int(max_tokens * avg_chars_per_token)
    total_chars = 0
    kept = []

    for chunk in chunks:
        text_len = len(chunk.get("text", ""))
        if total_chars + text_len > max_chars and kept:
            logger.info(
                "Context truncated: kept %d/%d chunks (budget: %d tokens)",
                len(kept),
                len(chunks),
                max_tokens,
            )
            break
        kept.append(chunk)
        total_chars += text_len

    return kept
