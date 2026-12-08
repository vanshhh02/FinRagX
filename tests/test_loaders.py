"""Tests for the upgraded app/ingest/loaders.py — page-level metadata."""

import os

import pytest

from app.ingest.loaders import load_document, _load_txt, _load_docx


class TestLoadDocumentTxt:
    def test_txt_returns_text_and_metadata(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("Hello world.\nSecond line.")
        text, meta = load_document(str(f))
        assert "Hello world" in text
        assert meta["filename"] == "test.txt"
        assert meta["source"] == "finance_doc"

    def test_txt_has_no_pages(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("content")
        _, meta = load_document(str(f))
        assert "pages" not in meta

    def test_empty_txt(self, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("")
        text, _ = load_document(str(f))
        assert text == ""


class TestLoadDocumentPdf:
    """Test PDF loading with page metadata.

    These tests use actual PDF files from the data directory if available,
    otherwise they're skipped.
    """

    @pytest.fixture
    def sample_pdf(self):
        pdf_path = os.path.join("data", "gdpr.pdf")
        if not os.path.exists(pdf_path):
            pytest.skip("gdpr.pdf not found in data/")
        return pdf_path

    def test_pdf_returns_pages_metadata(self, sample_pdf):
        text, meta = load_document(sample_pdf)
        assert len(text) > 0
        assert "pages" in meta
        assert "total_pages" in meta
        assert meta["total_pages"] > 0

    def test_pdf_pages_have_page_numbers(self, sample_pdf):
        _, meta = load_document(sample_pdf)
        for page in meta["pages"]:
            assert "page_number" in page
            assert "text" in page
            assert isinstance(page["page_number"], int)
            assert page["page_number"] >= 1

    def test_pdf_pages_are_sequential(self, sample_pdf):
        _, meta = load_document(sample_pdf)
        page_nums = [p["page_number"] for p in meta["pages"]]
        # Page numbers should be monotonically increasing
        assert page_nums == sorted(page_nums)


class TestLoadDocumentUnsupported:
    def test_unsupported_extension_returns_empty(self, tmp_path):
        f = tmp_path / "data.csv"
        f.write_text("a,b,c")
        text, meta = load_document(str(f))
        assert text == ""


class TestLoadTxtDirect:
    def test_reads_utf8(self, tmp_path):
        f = tmp_path / "unicode.txt"
        f.write_text("Ünïcödé text with spëcial characters", encoding="utf-8")
        text = _load_txt(str(f))
        assert "Ünïcödé" in text
