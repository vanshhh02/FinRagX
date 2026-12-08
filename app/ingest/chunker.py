"""
Sentence-level semantic chunking with page-level metadata tracking.

Uses spaCy for sentence segmentation and a transformer tokenizer
for accurate token counting. Chunks respect page boundaries when
page metadata is available.
"""

from __future__ import annotations

import logging
from typing import Any

import spacy
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)

MAX_TOKENS = 300
MAX_SENT_TOKENS = 200
OVERLAP = 2

_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load(
            "en_core_web_sm",
            disable=["ner", "tagger"]
        )
    return _nlp


def count_tokens(text: str) -> int:
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_SENT_TOKENS
        )
    )


def chunk_text_semantic(
    text: str,
    pages: list[dict[str, Any]] | None = None,
) -> list[str | dict[str, Any]]:
    """
    Split text into semantic chunks using spaCy sentence segmentation.

    Args:
        text: Full document text.
        pages: Optional list of page dicts with {page_number, text} from
               the PDF loader. When provided, each returned chunk is a dict
               with 'text' and 'page' keys instead of a plain string.

    Returns:
        If pages is None: list of chunk strings (backwards compatible).
        If pages is provided: list of dicts with {text, page} where page
        is the starting page number of the chunk.
    """
    if pages:
        return _chunk_with_pages(pages)
    return _chunk_plain(text)


def _chunk_plain(text: str) -> list[str]:
    """Original chunking — returns plain text chunks."""
    doc = get_nlp()(text)
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

    chunks = []
    current_chunk: list[str] = []
    current_tokens = 0

    for sent in sentences:
        sent_tokens = count_tokens(sent)

        if current_tokens + sent_tokens > MAX_TOKENS:
            if current_chunk:
                chunks.append(" ".join(current_chunk))

            current_chunk = current_chunk[-OVERLAP:]
            current_tokens = sum(count_tokens(s) for s in current_chunk)

        current_chunk.append(sent)
        current_tokens += sent_tokens

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def _chunk_with_pages(pages: list[dict]) -> list[dict]:
    """
    Chunk with page-level metadata tracking.

    Each page's text is chunked independently so chunks never cross
    page boundaries. This ensures accurate page citations.

    Returns list of dicts: {"text": str, "page": int}
    """
    chunks: list[dict] = []
    nlp = get_nlp()

    for page_info in pages:
        page_num = page_info["page_number"]
        page_text = page_info.get("text", "").strip()
        if not page_text:
            continue

        doc = nlp(page_text)
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

        current_chunk: list[str] = []
        current_tokens = 0

        for sent in sentences:
            sent_tokens = count_tokens(sent)

            if current_tokens + sent_tokens > MAX_TOKENS:
                if current_chunk:
                    chunks.append({
                        "text": " ".join(current_chunk),
                        "page": page_num,
                    })
                current_chunk = current_chunk[-OVERLAP:]
                current_tokens = sum(count_tokens(s) for s in current_chunk)

            current_chunk.append(sent)
            current_tokens += sent_tokens

        if current_chunk:
            chunks.append({
                "text": " ".join(current_chunk),
                "page": page_num,
            })

    return chunks
