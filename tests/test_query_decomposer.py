"""
Tests for the query decomposition agent.
"""

import json

import pytest

from app.agents.query_decomposer import (
    DecomposedQuery,
    decompose_query,
    decompose_rules,
    decompose_with_llm,
)


# ------------------------------------------------------------------
# Test: DecomposedQuery dataclass
# ------------------------------------------------------------------


class TestDecomposedQuery:
    def test_fields_defaults(self):
        """Default values for optional fields are sensible."""
        dq = DecomposedQuery(
            original_query="test", sub_queries=["test"], strategy="single"
        )
        assert dq.was_decomposed is False
        assert dq.synthesis_instruction == ""

    def test_to_dict_contains_expected_keys(self):
        dq = DecomposedQuery(
            original_query="q",
            sub_queries=["a", "b"],
            strategy="parallel",
            was_decomposed=True,
        )
        d = dq.to_dict()
        assert d["original_query"] == "q"
        assert d["sub_queries"] == ["a", "b"]
        assert d["strategy"] == "parallel"
        assert d["was_decomposed"] is True
        assert d["num_sub_queries"] == 2

    def test_to_dict_num_sub_queries_matches_list_length(self):
        dq = DecomposedQuery(
            original_query="q",
            sub_queries=["x", "y", "z"],
            strategy="sequential",
        )
        assert dq.to_dict()["num_sub_queries"] == 3


# ------------------------------------------------------------------
# Test: Rule-based decomposition (decompose_rules)
# ------------------------------------------------------------------


class TestDecomposeRules:
    def test_comparison_compare_keyword(self):
        """'compare X and Y' should be decomposed into two sub-queries."""
        result = decompose_rules("Compare GDPR and ISO 27001?")
        assert result is not None
        assert result.was_decomposed is True
        assert result.strategy == "parallel"
        assert len(result.sub_queries) == 2
        assert result.synthesis_instruction != ""

    def test_comparison_vs_keyword(self):
        result = decompose_rules("Compare GDPR vs NIST on encryption?")
        assert result is not None
        assert result.was_decomposed is True
        assert len(result.sub_queries) == 2

    def test_comparison_difference_between(self):
        result = decompose_rules("What is the difference between GDPR and CCPA?")
        assert result is not None
        assert result.was_decomposed is True
        assert len(result.sub_queries) == 2

    def test_comparison_contrast_keyword(self):
        result = decompose_rules("Contrast data masking and tokenization?")
        assert result is not None
        assert result.was_decomposed is True

    def test_comparison_sub_queries_contain_topics(self):
        result = decompose_rules("Compare encryption and hashing?")
        assert result is not None
        assert any("encryption" in sq for sq in result.sub_queries)
        assert any("hashing" in sq for sq in result.sub_queries)

    def test_comparison_synthesis_mentions_both_topics(self):
        result = decompose_rules("Compare encryption and hashing?")
        assert "encryption" in result.synthesis_instruction
        assert "hashing" in result.synthesis_instruction

    def test_multi_topic_what_does_and(self):
        """'What does X and Y' should decompose into two sub-queries."""
        result = decompose_rules("What does GDPR say and also ISO 27001 require?")
        assert result is not None
        assert result.was_decomposed is True
        assert result.strategy == "parallel"
        assert len(result.sub_queries) == 2

    def test_multi_topic_explain_and(self):
        result = decompose_rules("Explain data retention and also data deletion?")
        assert result is not None
        assert result.was_decomposed is True
        assert len(result.sub_queries) == 2

    def test_simple_query_returns_none(self):
        """Simple queries should not match any rule pattern."""
        result = decompose_rules("What does Article 32 say about encryption?")
        assert result is None

    def test_empty_query_returns_none(self):
        result = decompose_rules("")
        assert result is None

    def test_short_query_returns_none(self):
        result = decompose_rules("GDPR")
        assert result is None

    def test_whitespace_only_returns_none(self):
        result = decompose_rules("   ")
        assert result is None


# ------------------------------------------------------------------
# Test: LLM-based decomposition (decompose_with_llm)
# ------------------------------------------------------------------


class TestDecomposeWithLLM:
    def test_llm_decomposed_true(self):
        """When LLM returns decomposed=true, sub-queries are used."""
        llm_response = json.dumps(
            {
                "decomposed": True,
                "sub_queries": ["What is GDPR?", "What is CCPA?"],
                "strategy": "parallel",
                "synthesis": "Compare both regulations.",
            }
        )
        mock_llm = lambda _prompt: llm_response

        result = decompose_with_llm("Compare GDPR and CCPA", mock_llm)

        assert result.was_decomposed is True
        assert result.sub_queries == ["What is GDPR?", "What is CCPA?"]
        assert result.strategy == "parallel"
        assert result.synthesis_instruction == "Compare both regulations."

    def test_llm_decomposed_false(self):
        """When LLM says query is simple (decomposed=false), return original."""
        llm_response = json.dumps(
            {
                "decomposed": False,
                "sub_queries": ["What is GDPR?"],
                "strategy": "single",
                "synthesis": "",
            }
        )
        mock_llm = lambda _prompt: llm_response

        result = decompose_with_llm("What is GDPR?", mock_llm)

        assert result.was_decomposed is False
        assert result.sub_queries == ["What is GDPR?"]
        assert result.strategy == "single"

    def test_llm_malformed_json_graceful_fallback(self):
        """Malformed LLM output should fall back to returning the original query."""
        mock_llm = lambda _prompt: "This is not valid JSON at all!!!"

        result = decompose_with_llm("Some complex query", mock_llm)

        assert result.was_decomposed is False
        assert result.sub_queries == ["Some complex query"]
        assert result.strategy == "single"

    def test_llm_partial_json_fallback(self):
        """Truncated / partial JSON should fall back gracefully."""
        mock_llm = lambda _prompt: '{"decomposed": true, "sub_quer'

        result = decompose_with_llm("Some query", mock_llm)

        assert result.was_decomposed is False
        assert result.sub_queries == ["Some query"]

    def test_llm_empty_string_fallback(self):
        """Empty LLM response should fall back gracefully."""
        mock_llm = lambda _prompt: ""

        result = decompose_with_llm("Some query", mock_llm)

        assert result.was_decomposed is False
        assert result.sub_queries == ["Some query"]

    def test_llm_sequential_strategy(self):
        llm_response = json.dumps(
            {
                "decomposed": True,
                "sub_queries": ["Step 1 query", "Step 2 query"],
                "strategy": "sequential",
                "synthesis": "Chain the results.",
            }
        )
        mock_llm = lambda _prompt: llm_response

        result = decompose_with_llm("Do X then Y", mock_llm)

        assert result.strategy == "sequential"
        assert result.was_decomposed is True

    def test_llm_missing_strategy_defaults_to_parallel(self):
        """If LLM omits strategy, default to 'parallel'."""
        llm_response = json.dumps(
            {
                "decomposed": True,
                "sub_queries": ["Q1", "Q2"],
                "synthesis": "Combine.",
            }
        )
        mock_llm = lambda _prompt: llm_response

        result = decompose_with_llm("complex query", mock_llm)

        assert result.strategy == "parallel"

    def test_llm_missing_sub_queries_defaults_to_original(self):
        """If LLM omits sub_queries, fall back to original query."""
        llm_response = json.dumps(
            {
                "decomposed": True,
                "strategy": "parallel",
                "synthesis": "Combine.",
            }
        )
        mock_llm = lambda _prompt: llm_response

        result = decompose_with_llm("original query", mock_llm)

        assert result.sub_queries == ["original query"]

    def test_llm_receives_formatted_prompt(self):
        """Verify the LLM callable receives a prompt containing the user query."""
        captured = {}

        def capturing_llm(prompt: str) -> str:
            captured["prompt"] = prompt
            return json.dumps({"decomposed": False})

        decompose_with_llm("My specific query", capturing_llm)

        assert "My specific query" in captured["prompt"]


# ------------------------------------------------------------------
# Test: Main entry point (decompose_query)
# ------------------------------------------------------------------


class TestDecomposeQuery:
    def test_simple_query_no_llm(self):
        """Simple query with no LLM → single sub-query, not decomposed."""
        result = decompose_query("What does GDPR Article 5 say?", llm_fn=None)

        assert result.was_decomposed is False
        assert result.sub_queries == ["What does GDPR Article 5 say?"]
        assert result.strategy == "single"

    def test_comparison_uses_rules_before_llm(self):
        """Rule-based match should be returned even when llm_fn is provided."""
        mock_llm = lambda _: (_ for _ in ()).throw(
            AssertionError("LLM should not be called")
        )

        result = decompose_query("Compare GDPR and NIST?", llm_fn=mock_llm)

        assert result.was_decomposed is True
        assert len(result.sub_queries) == 2

    def test_multi_topic_uses_rules(self):
        result = decompose_query(
            "Explain data masking and also tokenization?", llm_fn=None
        )

        assert result.was_decomposed is True
        assert len(result.sub_queries) == 2

    def test_fallback_to_llm_when_rules_dont_match(self):
        """When rules don't match, llm_fn is invoked."""
        llm_response = json.dumps(
            {
                "decomposed": True,
                "sub_queries": ["Sub A", "Sub B"],
                "strategy": "parallel",
                "synthesis": "Merge.",
            }
        )
        mock_llm = lambda _prompt: llm_response

        result = decompose_query(
            "A complex query that rules won't catch", llm_fn=mock_llm
        )

        assert result.was_decomposed is True
        assert result.sub_queries == ["Sub A", "Sub B"]

    def test_llm_says_not_decomposed_returns_single(self):
        """If LLM says decomposed=false, main function falls through to single."""
        llm_response = json.dumps({"decomposed": False})
        mock_llm = lambda _prompt: llm_response

        result = decompose_query("A simple query for LLM", llm_fn=mock_llm)

        assert result.was_decomposed is False
        assert result.sub_queries == ["A simple query for LLM"]
        assert result.strategy == "single"

    def test_no_llm_no_rule_match_returns_single(self):
        result = decompose_query("Tell me about GDPR Article 32", llm_fn=None)

        assert result.was_decomposed is False
        assert result.sub_queries == ["Tell me about GDPR Article 32"]
        assert result.strategy == "single"

    def test_empty_query_no_llm(self):
        """Empty query should not crash and should return single."""
        result = decompose_query("", llm_fn=None)

        assert result.was_decomposed is False
        assert result.sub_queries == [""]
        assert result.strategy == "single"

    def test_very_short_query_no_llm(self):
        result = decompose_query("hi", llm_fn=None)

        assert result.was_decomposed is False
        assert result.sub_queries == ["hi"]
        assert result.strategy == "single"

    def test_original_query_preserved(self):
        """original_query field should always contain the input query."""
        query = "Compare encryption and hashing?"
        result = decompose_query(query, llm_fn=None)
        # decompose_rules strips the query, so compare to stripped
        assert result.original_query == query.strip()

    def test_llm_failure_returns_single_gracefully(self):
        """If llm_fn raises, should fall back to single query."""
        mock_llm = lambda _prompt: "not json"

        result = decompose_query(
            "Something complex the rules miss", llm_fn=mock_llm
        )

        assert result.was_decomposed is False
        assert result.sub_queries == ["Something complex the rules miss"]
        assert result.strategy == "single"
