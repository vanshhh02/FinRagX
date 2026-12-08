"""
BM25 sparse retriever for keyword-level matching.

Complements the dense (embedding) retriever — catches exact keyword matches
like article numbers, company names, and regulatory terms that dense models miss.
"""

from __future__ import annotations

import logging
import os
import pickle
import re
from typing import Any

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer with lowercasing."""
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """
    BM25-based sparse retriever backed by rank_bm25.

    Stores tokenized corpus alongside metadata so we can
    build the index once during ingestion and reload it at query time.
    """

    def __init__(self):
        self.bm25: BM25Okapi | None = None
        self.corpus_meta: list[dict[str, Any]] = []
        self.tokenized_corpus: list[list[str]] = []

    # ------------------------------------------------------------------
    # Build index from ingested chunks
    # ------------------------------------------------------------------

    def build_index(self, chunks: list[dict[str, Any]]) -> None:
        """
        Build the BM25 index from a list of chunk dicts.

        Each chunk must have at minimum: {"chunk_text": str, "filename": str}
        """
        self.corpus_meta = chunks
        self.tokenized_corpus = [
            _tokenize(c.get("chunk_text", "")) for c in chunks
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        logger.info("Built BM25 index over %d chunks", len(chunks))

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 20) -> list[dict[str, Any]]:
        """
        Retrieve top-K chunks by BM25 score.

        Returns list of dicts: {document, chunk_id, text, score, source: "bm25"}
        """
        if self.bm25 is None:
            logger.warning("BM25 index not loaded — returning empty results")
            return []

        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Pair scores with indices and sort
        scored_indices = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:top_k]

        results = []
        for idx, score in scored_indices:
            if score <= 0.0:
                continue

            meta = self.corpus_meta[idx]
            results.append(
                {
                    "document": meta.get("filename", "unknown"),
                    "chunk_id": meta.get("chunk_id", idx),
                    "text": meta.get("chunk_text", ""),
                    "score": float(score),
                    "source": "bm25",
                }
            )

        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str = "data") -> None:
        """Save BM25 index + metadata to disk."""
        os.makedirs(path, exist_ok=True)
        payload = {
            "corpus_meta": self.corpus_meta,
            "tokenized_corpus": self.tokenized_corpus,
        }
        with open(os.path.join(path, "bm25_index.pkl"), "wb") as f:
            pickle.dump(payload, f)
        logger.info("Saved BM25 index to %s", path)

    @classmethod
    def load(cls, path: str = "data") -> "BM25Retriever":
        """Load BM25 index from disk."""
        index_path = os.path.join(path, "bm25_index.pkl")

        retriever = cls()

        if not os.path.exists(index_path):
            logger.warning("No BM25 index found at %s", index_path)
            return retriever

        with open(index_path, "rb") as f:
            payload = pickle.load(f)

        retriever.corpus_meta = payload["corpus_meta"]
        retriever.tokenized_corpus = payload["tokenized_corpus"]
        retriever.bm25 = BM25Okapi(retriever.tokenized_corpus)

        logger.info(
            "Loaded BM25 index with %d chunks from %s",
            len(retriever.corpus_meta),
            path,
        )
        return retriever
