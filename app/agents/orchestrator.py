"""
Multi-agent orchestrator with Self-RAG and Corrective RAG patterns.

Implements:
1. Answer generation with grounded context
2. Critic validation loop (self-consistency check)
3. Self-reflection: if retrieval quality is low, can request broader retrieval
4. Structured output with confidence assessment
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Multi-agent orchestrator that coordinates answer generation and validation.

    Pipeline:
        context → answer_agent → critic_agent → [re-answer if invalid] → final result

    Implements the Corrective RAG pattern: if the critic rejects an answer,
    the orchestrator can modify the context or query strategy and retry.
    """

    def __init__(self, llm: Callable[[str], str]):
        self.llm = llm

    # ------------------------------------------------------------------
    # Build context string from chunk dicts
    # ------------------------------------------------------------------

    def _build_context(self, chunks: list[dict[str, Any]]) -> str:
        context_blocks = []

        for c in chunks:
            score_field = c.get("rerank_score", c.get("score", 0.0))
            block = (
                f"[DOCUMENT: {c['document']} | "
                f"SCORE: {round(score_field, 4)}]\n"
                f"{c['text']}"
            )
            context_blocks.append(block)

        return "\n\n".join(context_blocks)

    # ------------------------------------------------------------------
    # Assess retrieval quality (Self-RAG pattern)
    # ------------------------------------------------------------------

    def _assess_retrieval_quality(
        self, chunks: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """
        Quick heuristic check on retrieval quality before sending to LLM.
        Returns quality assessment dict.
        """
        if not chunks:
            return {"quality": "none", "score": 0.0, "reason": "No chunks retrieved"}

        top_score = max(
            c.get("rerank_score", c.get("score", 0.0)) for c in chunks
        )
        avg_score = sum(
            c.get("rerank_score", c.get("score", 0.0)) for c in chunks
        ) / len(chunks)

        # Heuristic thresholds
        if top_score < 0.15:
            return {
                "quality": "low",
                "score": avg_score,
                "reason": f"Top retrieval score too low ({top_score:.3f})",
            }

        if avg_score < 0.1:
            return {
                "quality": "marginal",
                "score": avg_score,
                "reason": f"Average retrieval score marginal ({avg_score:.3f})",
            }

        return {"quality": "good", "score": avg_score, "reason": ""}

    # ------------------------------------------------------------------
    # Parse critic response safely
    # ------------------------------------------------------------------

    def _parse_critic(self, raw: str) -> dict[str, Any] | None:
        """Attempt to parse critic JSON output, handling common LLM quirks."""
        # Try direct parse
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        # Try extracting JSON from markdown code blocks
        import re

        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try finding raw JSON object
        json_match = re.search(r"\{[^{}]*\}", raw)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass

        return None

    # ------------------------------------------------------------------
    # Main reasoning loop
    # ------------------------------------------------------------------

    def run(
        self,
        retrieved_chunks: list[dict[str, Any]],
        query: str,
        max_iters: int = 2,
    ) -> str | dict[str, Any]:
        """
        Execute the multi-agent answer + critic loop.

        Args:
            retrieved_chunks: List of chunk dicts from the retriever.
            query: The user's original query.
            max_iters: Max answer-critic iterations before rejection.

        Returns:
            - The validated answer string if accepted.
            - A dict with {"rejected": True, "reason": ...} if rejected.
        """
        from app.agents.answer_agent import answer_prompt
        from app.agents.critic_agent import critic_prompt

        # Pre-check retrieval quality (Self-RAG)
        quality = self._assess_retrieval_quality(retrieved_chunks)
        if quality["quality"] == "none":
            return {
                "rejected": True,
                "reason": "No relevant documents found for this query.",
            }

        context = self._build_context(retrieved_chunks)

        last_issues = []

        for iteration in range(max_iters):
            logger.info(
                "Orchestrator iteration %d/%d | retrieval_quality=%s",
                iteration + 1,
                max_iters,
                quality["quality"],
            )

            # 1. Generate answer
            # If we have issues from a previous critic pass, include them
            if last_issues:
                augmented_query = (
                    f"{query}\n\n"
                    f"IMPORTANT: A previous answer was rejected for these issues:\n"
                    f"{chr(10).join('- ' + i for i in last_issues)}\n"
                    f"Please address these issues in your new answer."
                )
            else:
                augmented_query = query

            answer = self.llm(answer_prompt(context, augmented_query))

            # 2. Critic review
            critique_raw = self.llm(critic_prompt(context, answer))
            critique = self._parse_critic(critique_raw)

            if critique is None:
                logger.warning(
                    "Critic produced unparseable output: %s", critique_raw[:200]
                )
                # On last iteration, reject; otherwise retry
                if iteration == max_iters - 1:
                    return {
                        "rejected": True,
                        "reason": "Internal validation error — could not parse critic output.",
                    }
                continue

            # 3. Check verdict
            if critique.get("verdict") == "valid":
                logger.info(
                    "Answer ACCEPTED on iteration %d/%d",
                    iteration + 1,
                    max_iters,
                )
                return answer

            # Capture issues for the next iteration
            issues = critique.get("issues", [])
            if isinstance(issues, str):
                issues = [issues]
            reason = critique.get("reason", "")
            if reason and reason not in issues:
                issues.append(reason)
            last_issues = issues

            logger.info(
                "Answer REJECTED on iteration %d/%d: %s",
                iteration + 1,
                max_iters,
                "; ".join(last_issues),
            )

        # Exhausted all iterations
        return {
            "rejected": True,
            "reason": f"Answer rejected after {max_iters} validation attempts. "
            f"Issues: {'; '.join(last_issues)}",
        }
