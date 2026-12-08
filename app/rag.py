"""
Enterprise RAG Pipeline v2 — the central orchestration layer.

Coordinates:
1. Input guardrails (validation, PII, injection detection)
2. Semantic cache check (avoid redundant LLM calls)
3. Query routing (factual / comparison / summary / OOD)
4. Query decomposition (multi-hop query support)
5. Hybrid retrieval (dense + BM25 → RRF → rerank)
6. Multi-agent answer generation + critic validation
7. Provenance tracking (citations, source attribution)
8. Confidence calibration
9. Pipeline tracing (span-level latency tracking)
"""

from __future__ import annotations

import logging
import time
from typing import Any

from app.agents.orchestrator import Orchestrator
from app.agents.query_decomposer import decompose_query
from app.agents.router_agent import QueryIntent, classify_query
from app.config import get_config
from app.guardrails import truncate_context, validate_query
from app.hierarchical_retriever import HierarchicalRetriever
from app.llm import llm
from app.provenance import build_provenance
from app.semantic_cache import SemanticCache
from app.tracing import PipelineTrace

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Enterprise Hybrid RAG Pipeline v2.

    Full flow:
        Query → Guardrails → Cache Check → Router → Decomposer →
        Retriever → Reranker → Orchestrator (Answer + Critic loop) →
        Provenance → Cache Store → Response

    New in v2:
        - Semantic cache (40-60% cost reduction)
        - Query decomposition (multi-hop support)
        - Full pipeline tracing (span-level latency)
        - Confidence calibration with retrieval quality signal
    """

    def __init__(self, top_k: int = 5):
        self.retriever = HierarchicalRetriever()
        self.orch = Orchestrator(llm)
        self.top_k = top_k
        self.cache = SemanticCache(
            dimension=get_config().embedding.dimension,
            similarity_threshold=0.92,
            ttl_seconds=3600,
            max_entries=500,
        )

    # ------------------------------------------------------------------
    # Confidence calibration
    # ------------------------------------------------------------------

    @staticmethod
    def _calibrate_confidence(
        chunks: list[dict[str, Any]],
        was_rejected: bool,
    ) -> float:
        """
        Calibrate confidence score from retrieval and validation signals.

        Uses a weighted combination of:
        - Top rerank score (primary signal)
        - Score distribution spread (narrow = higher confidence)
        - Critic validation result
        """
        if was_rejected or not chunks:
            return 0.0

        scores = [
            c.get("rerank_score", c.get("score", 0.0)) for c in chunks
        ]
        top_score = max(scores)
        avg_score = sum(scores) / len(scores)
        spread = top_score - min(scores) if len(scores) > 1 else 0.0

        # Narrow spread + high top score = high confidence
        confidence = (0.5 * top_score) + (0.3 * avg_score) + (0.2 * (1 - spread))
        confidence = max(0.05, min(0.95, confidence))

        return round(confidence, 3)

    # ------------------------------------------------------------------
    # Query embedding (for cache)
    # ------------------------------------------------------------------

    @staticmethod
    def _get_query_embedding(query: str) -> list[float]:
        """Get normalized embedding for a query (used by semantic cache)."""
        from app.ingest.embedder import get_query_embedding
        return get_query_embedding(query)

    # ------------------------------------------------------------------
    # Build rejection response
    # ------------------------------------------------------------------

    @staticmethod
    def _reject(
        reason: str,
        intent: str,
        start_time: float,
        trace: PipelineTrace | None = None,
    ) -> dict[str, Any]:
        latency = round((time.perf_counter() - start_time) * 1000, 1)
        response = {
            "rejected": True,
            "answer": None,
            "confidence": 0.0,
            "sources": [],
            "citations": [],
            "reason": reason,
            "intent": intent,
            "latency_ms": latency,
        }
        if trace:
            response["_trace"] = trace.summary()
        return response

    # ------------------------------------------------------------------
    # Main RAG execution
    # ------------------------------------------------------------------

    def run(self, query: str) -> dict[str, Any]:
        """
        Execute the full RAG pipeline with caching and tracing.

        Returns:
            Dict with keys: rejected, answer, confidence, sources, citations,
            intent, latency_ms, reason (if rejected), _trace (debug info).
        """
        start_time = time.perf_counter()
        trace = PipelineTrace(query=query)
        trace.start_time = start_time

        # 1. Input guardrails
        with trace.span("guardrails") as s:
            validation = validate_query(query)
            s.attributes["is_valid"] = validation.is_valid
            if not validation.is_valid:
                s.attributes["reason"] = validation.reason

        if not validation.is_valid:
            logger.warning("Query rejected by guardrails: %s", validation.reason)
            return self._reject(validation.reason, "rejected", start_time, trace)

        clean_query = validation.sanitized_query or query

        # 2. Semantic cache check
        with trace.span("cache_check") as s:
            query_embedding = self._get_query_embedding(clean_query)
            cached = self.cache.get(query_embedding)
            s.attributes["cache_hit"] = cached is not None

        if cached is not None:
            cached["latency_ms"] = self._elapsed_ms(start_time)
            cached["_trace"] = trace.summary()
            logger.info("Serving from semantic cache (latency=%.1fms)", cached["latency_ms"])
            return cached

        # 3. Query routing
        with trace.span("routing") as s:
            intent = classify_query(clean_query, llm_fn=llm)
            s.attributes["intent"] = intent.value

        if intent == QueryIntent.OUT_OF_SCOPE:
            logger.info("Query classified as OUT_OF_SCOPE, rejecting")
            return self._reject(
                "This query appears to be outside the scope of the "
                "available financial/compliance documents.",
                intent.value,
                start_time,
                trace,
            )

        # 4. Query decomposition (for multi-hop queries)
        with trace.span("decomposition") as s:
            decomposed = decompose_query(clean_query, llm_fn=llm)
            s.attributes["was_decomposed"] = decomposed.was_decomposed
            s.attributes["num_sub_queries"] = len(decomposed.sub_queries)

        # 5. Hybrid retrieval (dense + BM25 → RRF → rerank)
        all_chunks: list[dict[str, Any]] = []
        for i, sub_query in enumerate(decomposed.sub_queries):
            with trace.span(f"retrieval_sub_{i}", query=sub_query[:80]) as s:
                chunks = self.retriever.retrieve(sub_query)
                s.attributes["num_chunks"] = len(chunks)
                all_chunks.extend(chunks)

        # Deduplicate chunks by (document, text hash)
        seen = set()
        retrieved_chunks = []
        for c in all_chunks:
            key = f"{c['document']}::{hash(c['text'])}"
            if key not in seen:
                seen.add(key)
                retrieved_chunks.append(c)

        if not retrieved_chunks:
            return self._reject(
                "No relevant documents found.",
                intent.value,
                start_time,
                trace,
            )

        # 6. Token budget enforcement
        with trace.span("truncation") as s:
            retrieved_chunks = truncate_context(retrieved_chunks)
            s.attributes["num_chunks_after"] = len(retrieved_chunks)

        # 7. Multi-agent orchestration (answer + critic loop)
        with trace.span("orchestration") as s:
            # If decomposed, add synthesis instruction to query
            orchestration_query = clean_query
            if decomposed.was_decomposed and decomposed.synthesis_instruction:
                orchestration_query = (
                    f"{clean_query}\n\n"
                    f"Note: {decomposed.synthesis_instruction}"
                )

            result = self.orch.run(retrieved_chunks, orchestration_query, max_iters=2)
            s.attributes["was_rejected"] = isinstance(result, dict) and result.get("rejected")

        # If rejected by critic
        if isinstance(result, dict) and result.get("rejected"):
            trace.end_time = time.perf_counter()
            trace.log_trace()
            result["intent"] = intent.value
            result["confidence"] = 0.0
            result["sources"] = []
            result["citations"] = []
            result["answer"] = None
            result["latency_ms"] = self._elapsed_ms(start_time)
            result["_trace"] = trace.summary()
            return result

        # 8. Build provenance trace
        with trace.span("provenance") as s:
            answer = result
            provenance = build_provenance(clean_query, answer, retrieved_chunks)
            s.attributes["num_citations"] = len(provenance.citations)

        # 9. Confidence calibration
        confidence = self._calibrate_confidence(retrieved_chunks, was_rejected=False)

        # 10. Build structured response
        sources = list({c["document"] for c in retrieved_chunks})

        citations = []
        for c_data in provenance.citations:
            citations.append(c_data.to_dict())

        latency = self._elapsed_ms(start_time)
        trace.end_time = time.perf_counter()
        trace.log_trace()

        response = {
            "rejected": False,
            "answer": provenance.annotated_answer,
            "confidence": confidence,
            "sources": sources,
            "citations": citations,
            "intent": intent.value,
            "latency_ms": latency,
            "reason": None,
            "_decomposed": decomposed.was_decomposed,
            "_contexts": [c["text"] for c in retrieved_chunks if c.get("text")],
            "_trace": trace.summary(),
        }

        # 11. Store in semantic cache
        self.cache.put(clean_query, query_embedding, response)

        logger.info(
            "RAG pipeline complete",
            extra={
                "intent": intent.value,
                "confidence": confidence,
                "num_sources": len(sources),
                "num_citations": len(citations),
                "latency_ms": latency,
                "cache_stored": True,
                "decomposed": decomposed.was_decomposed,
            },
        )

        return response

    @staticmethod
    def _elapsed_ms(start: float) -> float:
        return round((time.perf_counter() - start) * 1000, 1)
