"""
Tests for the multi-agent orchestrator.
"""

import json

import pytest

from app.agents.orchestrator import Orchestrator


class MockLLM:
    """Deterministic mock LLM for testing the orchestrator logic."""

    def __init__(self, answer: str = "Test answer.", critic_verdict: str = "valid"):
        self.answer = answer
        self.critic_verdict = critic_verdict
        self.call_count = 0

    def __call__(self, prompt: str) -> str:
        self.call_count += 1

        # Critic path
        if "strict" in prompt.lower() and "reviewer" in prompt.lower():
            return json.dumps({
                "verdict": self.critic_verdict,
                "reason": "Test reason",
            })

        # Answer path
        return self.answer


class TestOrchestrator:
    def test_accepted_answer(self):
        """When critic says valid, answer should be returned."""
        llm = MockLLM(answer="Article 32 requires encryption.", critic_verdict="valid")
        orch = Orchestrator(llm)

        chunks = [
            {
                "document": "gdpr.pdf",
                "chunk_id": 0,
                "text": "Article 32 requires encryption of personal data.",
                "score": 0.9,
            }
        ]

        result = orch.run(chunks, "What does Article 32 say?")
        assert isinstance(result, str)
        assert "encryption" in result.lower()

    def test_rejected_answer(self):
        """When critic repeatedly says invalid, should return rejection dict."""
        llm = MockLLM(
            answer="Some hallucinated answer.",
            critic_verdict="invalid",
        )
        orch = Orchestrator(llm)

        chunks = [
            {
                "document": "gdpr.pdf",
                "chunk_id": 0,
                "text": "Article 32 text here.",
                "score": 0.5,
            }
        ]

        result = orch.run(chunks, "Does GDPR grant free internet?", max_iters=2)
        assert isinstance(result, dict)
        assert result["rejected"] is True

    def test_empty_chunks_rejected(self):
        """Empty chunks should trigger quality check rejection."""
        llm = MockLLM()
        orch = Orchestrator(llm)

        result = orch.run([], "Any query")
        assert isinstance(result, dict)
        assert result["rejected"] is True

    def test_low_quality_retrieval(self):
        """Very low score chunks should still attempt answer if not empty."""
        llm = MockLLM(answer="Low confidence answer", critic_verdict="valid")
        orch = Orchestrator(llm)

        chunks = [
            {
                "document": "test.pdf",
                "chunk_id": 0,
                "text": "Some vaguely related text.",
                "score": 0.05,
            }
        ]

        result = orch.run(chunks, "Test query")
        # Should still attempt — quality check only rejects on truly empty
        assert isinstance(result, str)

    def test_critic_json_parse_failure(self):
        """Orchestrator should handle malformed critic output gracefully."""

        class BadCriticLLM:
            def __init__(self):
                self.call_count = 0

            def __call__(self, prompt: str) -> str:
                self.call_count += 1
                if "reviewer" in prompt.lower():
                    return "This is not JSON at all!!!"
                return "Test answer"

        orch = Orchestrator(BadCriticLLM())
        chunks = [
            {"document": "a.pdf", "chunk_id": 0, "text": "Content.", "score": 0.8}
        ]
        result = orch.run(chunks, "test", max_iters=2)
        assert isinstance(result, dict)
        assert result["rejected"] is True

    def test_max_iterations_respected(self):
        """Should not exceed max_iters."""
        llm = MockLLM(answer="answer", critic_verdict="invalid")
        orch = Orchestrator(llm)

        chunks = [
            {"document": "a.pdf", "chunk_id": 0, "text": "Content.", "score": 0.8}
        ]

        result = orch.run(chunks, "test", max_iters=3)
        # 3 iterations × 2 calls (answer + critic) = 6 calls
        assert llm.call_count == 6
        assert isinstance(result, dict)
        assert result["rejected"] is True
