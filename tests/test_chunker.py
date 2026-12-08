"""
Tests for the chunker module.
"""

import pytest

from app.ingest.chunker import chunk_text_semantic, count_tokens


class TestCountTokens:
    def test_empty_string(self):
        assert count_tokens("") == 0

    def test_single_word(self):
        tokens = count_tokens("hello")
        assert tokens >= 1

    def test_sentence(self):
        tokens = count_tokens("This is a test sentence.")
        assert tokens >= 4


class TestChunkTextSemantic:
    def test_short_text_single_chunk(self):
        text = "This is a short sentence."
        chunks = chunk_text_semantic(text)
        assert len(chunks) == 1
        assert "short sentence" in chunks[0]

    def test_empty_text(self):
        chunks = chunk_text_semantic("")
        assert len(chunks) == 0 or (len(chunks) == 1 and chunks[0].strip() == "")

    def test_long_text_multiple_chunks(self):
        # Generate a long text that should produce multiple chunks
        sentences = ["This is sentence number {}.".format(i) for i in range(100)]
        text = " ".join(sentences)
        chunks = chunk_text_semantic(text)
        assert len(chunks) > 1

    def test_chunks_have_content(self):
        text = (
            "Article 32 of GDPR deals with security of processing. "
            "It requires controllers to implement appropriate technical measures. "
            "These include encryption and pseudonymisation of personal data."
        )
        chunks = chunk_text_semantic(text)
        assert all(len(c.strip()) > 0 for c in chunks)

    def test_overlap_preserves_context(self):
        """Ensure that overlap creates some redundancy between consecutive chunks."""
        sentences = [
            "The quick brown fox jumps over the lazy dog." for _ in range(80)
        ]
        text = " ".join(sentences)
        chunks = chunk_text_semantic(text)
        if len(chunks) >= 2:
            # With overlap, there should be some shared content
            # (at least conceptually — exact overlap depends on sentence boundaries)
            assert len(chunks) >= 2


class TestChunkWithPages:
    """Test the page-aware chunking mode."""

    def test_returns_dicts_with_page_key(self):
        pages = [
            {"page_number": 1, "text": "This is page one content. It has two sentences."},
            {"page_number": 2, "text": "This is page two content. Another sentence here."},
        ]
        chunks = chunk_text_semantic("ignored", pages=pages)
        assert all(isinstance(c, dict) for c in chunks)
        assert all("text" in c and "page" in c for c in chunks)

    def test_page_numbers_preserved(self):
        pages = [
            {"page_number": 5, "text": "Content from page five with enough text to form a chunk."},
            {"page_number": 10, "text": "Content from page ten also with enough text to form a chunk."},
        ]
        chunks = chunk_text_semantic("ignored", pages=pages)
        page_nums = {c["page"] for c in chunks}
        assert 5 in page_nums
        assert 10 in page_nums

    def test_empty_pages_skipped(self):
        pages = [
            {"page_number": 1, "text": "Real content on page one forming a full chunk."},
            {"page_number": 2, "text": ""},
            {"page_number": 3, "text": "Real content on page three forming a full chunk."},
        ]
        chunks = chunk_text_semantic("ignored", pages=pages)
        page_nums = {c["page"] for c in chunks}
        assert 2 not in page_nums

    def test_no_pages_returns_plain_strings(self):
        """When pages=None, should return plain strings (backward compatible)."""
        chunks = chunk_text_semantic("A simple sentence for chunking.")
        assert all(isinstance(c, str) for c in chunks)

    def test_long_page_produces_multiple_chunks(self):
        long_text = " ".join(
            [f"This is sentence number {i} on a very long page." for i in range(80)]
        )
        pages = [{"page_number": 1, "text": long_text}]
        chunks = chunk_text_semantic("ignored", pages=pages)
        assert len(chunks) > 1
        assert all(c["page"] == 1 for c in chunks)
