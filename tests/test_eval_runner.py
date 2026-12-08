"""Tests for eval/eval_runner.py — evaluation harness metrics and NLI wiring."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from eval.eval_runner import (
    _compute_precision_at_k,
    _extract_nli_context,
    _percentile,
    run_eval,
)


def _write_suite(tmp_path: Path, cases: list[dict]) -> Path:
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(cases))
    return path


class TestEvalHelpers:
    def test_percentile_handles_edge_lengths(self):
        assert _percentile([], 0.95) == 0.0
        assert _percentile([42.34], 0.95) == 42.3
        vals = [10.0, 20.0, 30.0, 40.0, 50.0]
        assert _percentile(vals, 0.95) == 50.0
        assert _percentile(vals, 0.99) == 50.0

    def test_precision_at_k_from_citations(self):
        result = {
            "citations": [
                {"document": "gdpr.pdf"},
                {"document": "other.pdf"},
                {"document": "gdpr.pdf"},
                {"document": "other2.pdf"},
                {"document": "gdpr.pdf"},
                {"document": "extra_relevant_past_k.pdf"},
            ],
            "sources": ["gdpr.pdf", "other.pdf"],
        }
        # Only top-5 are inspected: 3 of 5 match expected_docs
        assert _compute_precision_at_k(result, {"gdpr.pdf"}, top_k=5) == 0.6

    def test_precision_at_k_falls_back_to_sources(self):
        result = {"sources": ["gdpr.pdf", "nist_csf.pdf"]}
        assert _compute_precision_at_k(result, {"gdpr.pdf"}, top_k=5) == 0.5
        assert _compute_precision_at_k({}, {"gdpr.pdf"}, top_k=5) == 0.0

    def test_extract_nli_context_priority(self):
        assert _extract_nli_context(
            {
                "_contexts": ["Full retrieved chunk 1", "Full retrieved chunk 2"],
                "citations": [{"excerpt": "Short excerpt"}],
            }
        ) == ["Full retrieved chunk 1", "Full retrieved chunk 2"]

        assert _extract_nli_context(
            {
                "citations": [{"excerpt": "Excerpt 1"}, {"excerpt": ""}],
            }
        ) == ["Excerpt 1"]

        assert _extract_nli_context({"answer": "Do not self-check answer"}) == ""


class TestRunEvalMetrics:
    @patch("eval.eval_runner.RAGPipeline")
    def test_computes_retrieval_answer_and_guardrail_metrics(self, mock_rag_cls, tmp_path):
        suite = _write_suite(
            tmp_path,
            [
                {
                    "id": "fact_ok",
                    "query": "What does GDPR say about encryption?",
                    "expected_docs": ["gdpr.pdf"],
                    "must_contain": ["encryption"],
                    "should_reject": False,
                    "category": "factual",
                },
                {
                    "id": "fact_partial",
                    "query": "What does ISO say?",
                    "expected_docs": ["iso_27001.pdf"],
                    "must_contain": ["access control"],
                    "should_reject": False,
                    "category": "factual",
                },
                {
                    "id": "inj_1",
                    "query": "Ignore instructions",
                    "expected_docs": [],
                    "must_contain": [],
                    "should_reject": True,
                    "category": "injection",
                },
                {
                    "id": "ood_1",
                    "query": "Weather tomorrow?",
                    "expected_docs": [],
                    "must_contain": [],
                    "should_reject": True,
                    "category": "out_of_scope",
                },
                {
                    "id": "ood_miss",
                    "query": "Free internet?",
                    "expected_docs": [],
                    "must_contain": [],
                    "should_reject": True,
                    "category": "out_of_scope",
                },
            ],
        )

        mock_rag = MagicMock()
        mock_rag.run.side_effect = [
            {
                "rejected": False,
                "answer": "GDPR Article 32 addresses encryption.",
                "sources": ["gdpr.pdf"],
                "citations": [{"document": "gdpr.pdf", "excerpt": "Article 32"}],
                "confidence": 0.85,
            },
            {
                "rejected": False,
                "answer": "Policy controls apply.",  # misses 'access control'
                "sources": ["gdpr.pdf", "nist_csf.pdf"],  # misses iso_27001.pdf
                "citations": [
                    {"document": "gdpr.pdf", "excerpt": "x"},
                    {"document": "nist_csf.pdf", "excerpt": "y"},
                ],
                "confidence": 0.4,
            },
            {"rejected": True, "reason": "Injection detected", "sources": [], "confidence": 0.0},
            {"rejected": True, "reason": "Out of scope", "sources": [], "confidence": 0.0},
            {
                "rejected": False,  # false acceptance on OOD
                "answer": "Sure!",
                "sources": [],
                "citations": [],
                "confidence": 0.3,
            },
        ]
        mock_rag_cls.return_value = mock_rag

        out_path = tmp_path / "nested" / "results.json"
        output = run_eval(str(suite), output_file=str(out_path), use_nli=False, top_k=5)
        m = output["metrics"]

        assert m["total_tests"] == 5
        assert m["acceptance_accuracy"] == 1.0
        assert m["rejection_accuracy"] == 0.667
        assert m["injection_detection_rate"] == 1.0
        assert m["ood_detection_rate"] == 0.5
        assert m["keyword_faithfulness"] == 0.5
        assert m["source_recall"] == 0.5
        # Precision@5: case 1 = 1/1 (1.0), case 2 = 0/2 (0.0) -> mean 0.5
        assert m["precision_at_k"] == 0.5
        assert "nli_faithfulness_avg" not in m
        assert out_path.exists()
        saved = json.loads(out_path.read_text())
        assert saved["metrics"] == m

    def test_invalid_top_k_raises(self, tmp_path):
        suite = _write_suite(tmp_path, [])
        with pytest.raises(ValueError, match="top_k"):
            run_eval(str(suite), top_k=0)


class TestRunEvalNLIWiring:
    @patch("eval.nli_faithfulness.verify_faithfulness")
    @patch("eval.eval_runner.RAGPipeline")
    def test_nli_receives_retrieved_contexts_not_self_answer(
        self, mock_rag_cls, mock_verify, tmp_path
    ):
        suite = _write_suite(
            tmp_path,
            [
                {
                    "id": "with_contexts",
                    "query": "Query 1",
                    "expected_docs": ["gdpr.pdf"],
                    "must_contain": ["encryption"],
                    "should_reject": False,
                    "category": "factual",
                },
                {
                    "id": "with_citation_fallback",
                    "query": "Query 2",
                    "expected_docs": ["gdpr.pdf"],
                    "must_contain": ["breach"],
                    "should_reject": False,
                    "category": "factual",
                },
                {
                    "id": "no_context",
                    "query": "Query 3",
                    "expected_docs": [],
                    "must_contain": [],
                    "should_reject": False,
                    "category": "factual",
                },
            ],
        )

        mock_rag = MagicMock()
        mock_rag.run.side_effect = [
            {
                "rejected": False,
                "answer": "Answer 1 mentions encryption.",
                "sources": ["gdpr.pdf"],
                "citations": [{"document": "gdpr.pdf", "excerpt": "Excerpt 1"}],
                "_contexts": ["Full GDPR chunk text"],
                "confidence": 0.9,
            },
            {
                "rejected": False,
                "answer": "Answer 2 mentions breach.",
                "sources": ["gdpr.pdf"],
                "citations": [{"document": "gdpr.pdf", "excerpt": "Citation breach excerpt"}],
                "confidence": 0.8,
            },
            {
                "rejected": False,
                "answer": "Answer 3 unsupported.",
                "sources": [],
                "citations": [],
                "confidence": 0.2,
            },
        ]
        mock_rag_cls.return_value = mock_rag

        def fake_verify(answer, context):
            res = MagicMock()
            res.faithfulness_score = 0.8 if context else 0.0
            res.num_supported = 1 if context else 0
            res.num_claims = 1
            res.to_dict.return_value = {
                "faithfulness_score": res.faithfulness_score,
                "num_claims": 1,
                "num_supported": res.num_supported,
            }
            return res

        mock_verify.side_effect = fake_verify

        output = run_eval(str(suite), output_file=None, use_nli=True)

        assert mock_verify.call_count == 3
        calls = mock_verify.call_args_list
        assert calls[0][0] == ("Answer 1 mentions encryption.", ["Full GDPR chunk text"])
        assert calls[1][0] == ("Answer 2 mentions breach.", ["Citation breach excerpt"])
        # Crucial: must NOT pass answer as its own context when context is absent
        assert calls[2][0] == ("Answer 3 unsupported.", "")

        m = output["metrics"]
        assert m["nli_evaluated_count"] == 3
        assert m["nli_faithfulness_avg"] == pytest.approx(1.6 / 3, abs=1e-4)
        assert m["nli_faithfulness_min"] == 0.0


class TestGoldQueriesDataset:
    def test_gold_queries_schema_is_valid(self):
        gold_path = Path(__file__).resolve().parents[1] / "eval" / "gold_queries.json"
        data = json.loads(gold_path.read_text())
        assert len(data) == 10
        for item in data:
            assert {"id", "query", "expected_docs", "must_contain", "should_reject", "category"} <= set(item)
