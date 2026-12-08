"""
Cross-encoder reranker for second-stage retrieval refinement.

Takes the top-K chunks from the retriever and re-scores them using
a cross-encoder model that sees (query, passage) pairs jointly,
producing much more accurate relevance scores than bi-encoder dot-product.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from sentence_transformers import CrossEncoder

from app.config import get_config

logger = logging.getLogger(__name__)

_reranker_model: CrossEncoder | None = None


def _get_model() -> CrossEncoder:
    """Lazy-load the cross-encoder model (heavy, only load once)."""
    global _reranker_model
    if _reranker_model is None:
        cfg = get_config().reranker
        logger.info("Loading reranker model: %s", cfg.model_name)
        _reranker_model = CrossEncoder(cfg.model_name, max_length=512)
    return _reranker_model


@dataclass
class RerankedChunk:
    """A chunk with both the original retrieval score and the reranker score."""

    document: str
    chunk_id: int
    text: str
    retrieval_score: float
    rerank_score: float


def rerank(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Rerank retrieved chunks using a cross-encoder.

    Args:
        query: The user's original query.
        chunks: List of chunk dicts with keys: document, chunk_id, text, score.
        top_k: Number of top results to keep. Defaults to config value.

    Returns:
        Reranked list of chunk dicts, sorted by rerank score descending.
        Each dict gets an additional 'rerank_score' field.
    """
    cfg = get_config().reranker

    if not cfg.enabled:
        logger.debug("Reranker disabled, returning chunks as-is")
        return chunks

    if not chunks:
        return []

    if top_k is None:
        top_k = cfg.top_k

    model = _get_model()

    # Build (query, passage) pairs for cross-encoder scoring
    pairs = [(query, chunk["text"]) for chunk in chunks]

    scores = model.predict(pairs)

    # Attach rerank scores and sort
    scored_chunks = []
    for chunk, rerank_score in zip(chunks, scores):
        enriched = {
            **chunk,
            "retrieval_score": chunk.get("score", 0.0),
            "rerank_score": float(rerank_score),
        }
        scored_chunks.append(enriched)

    scored_chunks.sort(key=lambda c: c["rerank_score"], reverse=True)

    logger.info(
        "Reranked %d → %d chunks | top rerank_score=%.4f",
        len(chunks),
        min(top_k, len(scored_chunks)),
        scored_chunks[0]["rerank_score"] if scored_chunks else 0.0,
    )

    return scored_chunks[:top_k]
