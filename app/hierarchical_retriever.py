"""
Hybrid retriever with Reciprocal Rank Fusion (RRF).

Combines dense (FAISS) and sparse (BM25) retrieval results using RRF,
then passes through a cross-encoder reranker for final ranking.
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import get_config
from app.ingest.embedder import get_query_embedding
from app.ingest.vector_store import LocalVectorStore
from app.retriever import BM25Retriever
from app.reranker import rerank

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    result_lists: list[list[dict[str, Any]]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """
    Merge multiple ranked result lists using Reciprocal Rank Fusion.

    RRF score = Σ 1 / (k + rank_i) across all lists where the chunk appears.
    This is robust to score scale differences between dense and sparse retrievers.

    Args:
        result_lists: List of result lists, each sorted by score descending.
        k: RRF constant (default 60, per the original paper).

    Returns:
        Fused results sorted by RRF score descending.
    """
    fused_scores: dict[str, float] = {}
    chunk_data: dict[str, dict] = {}

    for results in result_lists:
        for rank, chunk in enumerate(results):
            # Use (document, chunk_text_hash) as the unique key
            key = f"{chunk['document']}::{hash(chunk['text'])}"

            rrf_score = 1.0 / (k + rank + 1)
            fused_scores[key] = fused_scores.get(key, 0.0) + rrf_score

            # Keep the chunk data (prefer the version with higher original score)
            if key not in chunk_data or chunk["score"] > chunk_data[key]["score"]:
                chunk_data[key] = chunk

    # Sort by fused RRF score
    sorted_keys = sorted(fused_scores, key=fused_scores.get, reverse=True)

    fused_results = []
    for key in sorted_keys:
        chunk = {**chunk_data[key], "rrf_score": fused_scores[key]}
        fused_results.append(chunk)

    return fused_results


class HierarchicalRetriever:
    """
    Enterprise hybrid retriever pipeline:

    1. Dense retrieval (FAISS + e5-large-v2 embeddings)
    2. Sparse retrieval (BM25)
    3. Reciprocal Rank Fusion
    4. Cross-encoder reranking
    5. Document-grouped output
    """

    def __init__(
        self,
        top_k_dense: int | None = None,
        top_k_bm25: int | None = None,
        max_docs: int | None = None,
        max_chunks_per_doc: int | None = None,
    ):
        cfg = get_config().retriever

        self.top_k_dense = top_k_dense or cfg.dense_top_k
        self.top_k_bm25 = top_k_bm25 or cfg.bm25_top_k
        self.max_docs = max_docs or cfg.max_docs
        self.max_chunks_per_doc = max_chunks_per_doc or cfg.max_chunks_per_doc

        # Load indexes
        self.vs = LocalVectorStore.load()
        self.bm25 = BM25Retriever.load()

    # ------------------------------------------------------------------
    # Dense retrieval via FAISS
    # ------------------------------------------------------------------

    def _dense_retrieve(self, query: str) -> list[dict[str, Any]]:
        query_emb = get_query_embedding(query)
        raw = self.vs.query(query_emb, top_k=self.top_k_dense)

        results = []
        for i, hit in enumerate(raw):
            meta = hit["metadata"]
            results.append(
                {
                    "document": meta.get("filename", "unknown"),
                    "chunk_id": meta.get("chunk_id", i),
                    "text": meta.get("chunk_text", ""),
                    "score": hit["score"],
                    "page": meta.get("page"),
                    "source": "dense",
                }
            )
        return results

    # ------------------------------------------------------------------
    # Full hybrid retrieval pipeline
    # ------------------------------------------------------------------

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        """
        Full retrieval pipeline: dense + BM25 → RRF fusion → rerank → group.

        Returns a flat list of chunk dicts, each with:
            document, chunk_id, text, score, rerank_score, page, source
        """
        # 1. Parallel retrieval (dense + sparse)
        dense_results = self._dense_retrieve(query)
        bm25_results = self.bm25.search(query, top_k=self.top_k_bm25)

        logger.info(
            "Retrieved %d dense + %d BM25 chunks",
            len(dense_results),
            len(bm25_results),
        )

        # 2. Reciprocal Rank Fusion
        if bm25_results:
            fused = reciprocal_rank_fusion([dense_results, bm25_results])
        else:
            # Fallback to dense-only if BM25 index not available
            fused = dense_results

        if not fused:
            return []

        # 3. Cross-encoder reranking
        reranked = rerank(query, fused)

        # 4. Group by document and limit chunks per doc
        doc_groups: dict[str, list[dict]] = {}
        for chunk in reranked:
            doc = chunk["document"]
            if doc not in doc_groups:
                doc_groups[doc] = []
            if len(doc_groups[doc]) < self.max_chunks_per_doc:
                doc_groups[doc].append(chunk)

        # 5. Flatten back, respecting max_docs
        results = []
        doc_count = 0
        for doc, chunks in doc_groups.items():
            if doc_count >= self.max_docs:
                break
            results.extend(chunks)
            doc_count += 1

        logger.info(
            "Final retrieval: %d chunks from %d documents",
            len(results),
            doc_count,
        )

        return results
