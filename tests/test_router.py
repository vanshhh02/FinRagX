"""
Tests for the query router agent.
"""

import pytest

from app.agents.router_agent import QueryIntent, classify_query, classify_query_rules


class TestRuleBasedClassification:
    def test_factual_query(self):
        """Factual queries should default to None (no rule match → LLM or default)."""
        result = classify_query_rules("What does Article 32 say about encryption?")
        assert result is None  # No rule match, goes to LLM/default

    def test_out_of_scope_weather(self):
        result = classify_query_rules("What is the weather today?")
        assert result == QueryIntent.OUT_OF_SCOPE

    def test_out_of_scope_joke(self):
        result = classify_query_rules("Tell me a joke")
        assert result == QueryIntent.OUT_OF_SCOPE

    def test_out_of_scope_recipe(self):
        result = classify_query_rules("How do I make a recipe for pasta?")
        assert result == QueryIntent.OUT_OF_SCOPE

    def test_comparison_query(self):
        result = classify_query_rules("Compare GDPR and NIST approaches")
        assert result == QueryIntent.COMPARISON

    def test_comparison_vs_query(self):
        result = classify_query_rules("GDPR vs ISO 27001 on access control")
        assert result == QueryIntent.COMPARISON

    def test_summary_query(self):
        result = classify_query_rules("Summarize the GDPR document")
        assert result == QueryIntent.SUMMARY

    def test_summary_overview_query(self):
        result = classify_query_rules("Give me an overview of NIST CSF")
        assert result == QueryIntent.SUMMARY


class TestClassifyQuery:
    def test_defaults_to_factual(self):
        """When no rules match and no LLM, should default to FACTUAL."""
        result = classify_query("What does GDPR Article 5 say?", llm_fn=None)
        assert result == QueryIntent.FACTUAL

    def test_ood_detected(self):
        result = classify_query("What's the weather forecast?", llm_fn=None)
        assert result == QueryIntent.OUT_OF_SCOPE

    def test_comparison_detected(self):
        result = classify_query(
            "What is the difference between GDPR and CCPA?", llm_fn=None
        )
        assert result == QueryIntent.COMPARISON
