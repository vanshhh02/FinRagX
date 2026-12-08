"""
Single-file incremental ingestion.

Adds a single PDF to the existing index without re-ingesting everything.

Usage:
    python -m scripts.ingest_single --file data/new_report.pdf
"""

from __future__ import annotations

import argparse
import logging
import os

from app.ingest.chunker import chunk_text_semantic
from app.ingest.embedder import get_embedding
from app.ingest.ingest_manager import IngestManager
from app.ingest.loaders import load_document
from app.ingest.vector_store import LocalVectorStore
from app.retriever import BM25Retriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def ingest_single(path: str, index_dir: str = "data") -> None:
    """Ingest a single file into existing FAISS + BM25 indexes.

    Uses IngestManager for hash-based deduplication — skips the file
    if it hasn't changed since the last ingestion.
    """
    if not os.path.exists(path):
        logger.error("File not found: %s", path)
        return

    # Check if file has changed since last ingestion
    manager = IngestManager()
    needs_ingest, file_hash, version = manager.should_ingest(path)
    if not needs_ingest:
        logger.info("File unchanged since last ingestion, skipping: %s", path)
        return

    logger.info("Ingesting (v%d): %s", version, path)

    # Load existing indexes
    vs = LocalVectorStore.load(index_dir)
    bm25 = BM25Retriever.load(index_dir)

    # Extract text and chunk
    text, metadata = load_document(path)
    if not text.strip():
        logger.warning("Empty document: %s", path)
        return

    chunks = chunk_text_semantic(text, pages=metadata.get("pages"))
    logger.info("Extracted %d chunks from %s", len(chunks), path)

    new_bm25_chunks = []
    for i, chunk in enumerate(chunks):
        if isinstance(chunk, dict):
            chunk_text = chunk["text"]
            chunk_page = chunk.get("page")
        else:
            chunk_text = chunk
            chunk_page = None

        emb = get_embedding(chunk_text)
        meta = {**metadata, "chunk_id": i, "chunk_text": chunk_text, "page": chunk_page}
        meta.pop("pages", None)
        vs.upsert(emb, meta)
        new_bm25_chunks.append(meta)

    # Save updated FAISS index
    vs.save(index_dir)

    # Rebuild BM25 with existing + new chunks
    all_chunks = bm25.corpus_meta + new_bm25_chunks
    bm25.build_index(all_chunks)
    bm25.save(index_dir)

    # Commit to manifest after successful ingestion
    doc_id = f"{os.path.basename(path)}::v{version}"
    manager.commit(path, doc_id, file_hash)

    logger.info("Ingestion complete: added %d chunks to indexes", len(chunks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a single document")
    parser.add_argument("--file", required=True, help="Path to document")
    parser.add_argument("--index-dir", default="data", help="Index directory")
    args = parser.parse_args()

    ingest_single(args.file, args.index_dir)
