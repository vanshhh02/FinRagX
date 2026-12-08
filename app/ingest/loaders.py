"""
Document loaders for PDF, DOCX, and TXT files.

Returns structured per-page output so that downstream chunking
can preserve page-level metadata for accurate citations.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import docx
import pdfplumber

logger = logging.getLogger(__name__)


@dataclass
class PageContent:
    """A single page of extracted text with metadata."""

    text: str
    page_number: int  # 1-indexed


def load_document(path: str) -> tuple[str, dict]:
    """
    Load a document and return (full_text, metadata).

    For PDFs, also populates metadata["pages"] with per-page text
    so chunking can track which page each chunk came from.

    Args:
        path: Absolute or relative path to the document.

    Returns:
        Tuple of (full_text, metadata_dict).
        metadata always contains: filename, source.
        For PDFs, metadata also contains:
            pages: list[dict] with {page_number, text} per page
            total_pages: int
    """
    ext = os.path.splitext(path)[1].lower()
    filename = os.path.basename(path)

    metadata = {
        "filename": filename,
        "source": "finance_doc",
    }

    if ext == ".pdf":
        text, pages = _load_pdf(path)
        metadata["pages"] = [
            {"page_number": p.page_number, "text": p.text} for p in pages
        ]
        metadata["total_pages"] = len(pages)

    elif ext == ".docx":
        text = _load_docx(path)

    elif ext == ".txt":
        text = _load_txt(path)

    else:
        logger.warning("Unsupported file type: %s", ext)
        text = ""

    return text, metadata


def _load_pdf(path: str) -> tuple[str, list[PageContent]]:
    """Extract text from PDF with per-page tracking."""
    pages: list[PageContent] = []
    full_text_parts: list[str] = []

    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            try:
                page_text = page.extract_text()
                if page_text:
                    page_text = page_text.strip()
                    pages.append(PageContent(text=page_text, page_number=i))
                    full_text_parts.append(page_text)
            except Exception as e:
                logger.debug("Failed to extract page %d from %s: %s", i, path, e)
                continue

    return "\n\n".join(full_text_parts), pages


def _load_docx(path: str) -> str:
    """Extract text from DOCX."""
    document = docx.Document(path)
    return "\n".join(para.text for para in document.paragraphs if para.text.strip())


def _load_txt(path: str) -> str:
    """Read plain text file."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
