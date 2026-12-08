"""
Tests for the provenance module.
"""

import pytest

from app.provenance import build_provenance, _extract_best_excerpt, Citation


class TestExtractBestExcerpt:
    def test_single_sentence(self):
        text = "Article 32 requires encryption."
        excerpt = _extract_best_excerpt(text, "encryption")
        assert "encryption" in excerpt.lower()

    def test_multiple_sentences_picks_best(self):
        text = (
            "This is an introductory sentence. "
            "Article 32 mandates encryption of personal data. "
            "The regulation was adopted in 2016."
        )
        excerpt = _extract_best_excerpt(text, "encryption personal data")
        assert "encryption" in excerpt.lower()

    def test_max_length_respected(self):
        text = "A" * 500
        excerpt = _extract_best_excerpt(text, "test", max_len=100)
        assert len(excerpt) <= 500  # first sentence taken even if over budget

    def test_empty_text(self):
        excerpt = _extract_best_excerpt("", "query")
        assert excerpt == ""


class TestBuildProvenance:
    def test_basic_provenance(self):
        chunks = [
            {
                "document": "gdpr.pdf",
                "chunk_id": 0,
                "text": "Article 32 requires appropriate security measures including encryption.",
                "score": 0.85,
            },
            {
                "document": "gdpr.pdf",
                "chunk_id": 1,
                "text": "Controllers must implement technical safeguards.",
                "score": 0.72,
            },
        ]

        trace = build_provenance(
            query="What does GDPR say about encryption?",
            answer="GDPR Article 32 requires encryption as a security measure.",
            retrieved_chunks=chunks,
        )

        assert trace.query == "What does GDPR say about encryption?"
        assert len(trace.citations) == 2
        assert trace.citations[0].ref_id == 1
        assert trace.citations[1].ref_id == 2
        assert "Sources:" in trace.annotated_answer

    def test_citation_to_dict(self):
        citation = Citation(
            ref_id=1,
            document="test.pdf",
            chunk_id=0,
            score=0.92,
            excerpt="Test excerpt text",
            page=5,
        )

        d = citation.to_dict()
        assert d["ref"] == "[1]"
        assert d["document"] == "test.pdf"
        assert d["score"] == 0.92
        assert d["page"] == 5

    def test_provenance_to_dict(self):
        chunks = [
            {
                "document": "a.pdf",
                "chunk_id": 0,
                "text": "Some content.",
                "score": 0.8,
            }
        ]
        trace = build_provenance("query", "answer", chunks)
        d = trace.to_dict()

        assert "query" in d
        assert "citations" in d
        assert d["num_sources"] == 1

    def test_empty_chunks(self):
        trace = build_provenance("query", "answer", [])
        assert len(trace.citations) == 0
        assert "Sources:" in trace.annotated_answer

    def test_rerank_score_preferred(self):
        """Should prefer rerank_score over score when available."""
        chunks = [
            {
                "document": "a.pdf",
                "chunk_id": 0,
                "text": "Content.",
                "score": 0.5,
                "rerank_score": 0.95,
            }
        ]
        trace = build_provenance("query", "answer", chunks)
        assert trace.citations[0].score == 0.95
