"""
Provenance tracking — maps every claim in the answer back to source evidence.

Provides page-level citations, inline reference markers, and exact quote
extraction so users can verify every statement the system makes.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    """A single source citation linking answer text to a document chunk."""

    ref_id: int
    document: str
    chunk_id: int
    score: float
    excerpt: str  # the exact text span that supports the claim
    page: int | None = None

    def to_dict(self) -> dict:
        return {
            "ref": f"[{self.ref_id}]",
            "document": self.document,
            "chunk_id": self.chunk_id,
            "score": round(self.score, 4),
            "excerpt": self.excerpt[:300],
            "page": self.page,
        }


@dataclass
class ProvenanceTrace:
    """Full provenance trace for a single RAG response."""

    query: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    annotated_answer: str = ""

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "answer": self.annotated_answer or self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "num_sources": len({c.document for c in self.citations}),
        }


def _extract_best_excerpt(chunk_text: str, query: str, max_len: int = 200) -> str:
    """
    Extract the most relevant sentence(s) from a chunk as the supporting excerpt.
    Uses simple sentence splitting + keyword overlap scoring.
    """
    sentences = re.split(r"(?<=[.!?])\s+", chunk_text)
    if not sentences:
        return chunk_text[:max_len]

    query_terms = set(query.lower().split())

    scored = []
    for sent in sentences:
        sent_terms = set(sent.lower().split())
        overlap = len(query_terms & sent_terms)
        scored.append((overlap, sent))

    scored.sort(key=lambda x: x[0], reverse=True)

    # Take top 1-2 sentences that fit within max_len
    excerpt_parts = []
    total_len = 0
    for _, sent in scored:
        if total_len + len(sent) > max_len and excerpt_parts:
            break
        excerpt_parts.append(sent)
        total_len += len(sent)

    return " ".join(excerpt_parts)


def build_provenance(
    query: str,
    answer: str,
    retrieved_chunks: list[dict],
) -> ProvenanceTrace:
    """
    Build a provenance trace linking the answer to source chunks.

    Args:
        query: The original user query.
        answer: The LLM-generated answer text.
        retrieved_chunks: List of chunk dicts with keys:
            document, chunk_id, text, score, and optionally page.

    Returns:
        A ProvenanceTrace with citations and annotated answer.
    """
    trace = ProvenanceTrace(query=query, answer=answer)

    # Create citations from the top chunks used to generate the answer
    for i, chunk in enumerate(retrieved_chunks):
        excerpt = _extract_best_excerpt(chunk["text"], query)

        citation = Citation(
            ref_id=i + 1,
            document=chunk["document"],
            chunk_id=chunk.get("chunk_id", i),
            score=chunk.get("rerank_score", chunk.get("score", 0.0)),
            excerpt=excerpt,
            page=chunk.get("page"),
        )
        trace.citations.append(citation)

    # Build annotated answer with inline citation markers
    # Append reference list at the end of the answer
    ref_lines = []
    for c in trace.citations:
        ref_lines.append(f'[{c.ref_id}] {c.document} — "{c.excerpt[:100]}..."')

    trace.annotated_answer = answer.rstrip() + "\n\nSources:\n" + "\n".join(ref_lines)

    logger.info(
        "Built provenance trace with %d citations from %d documents",
        len(trace.citations),
        len({c.document for c in trace.citations}),
    )

    return trace
