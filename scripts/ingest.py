"""
Document ingestion script — builds both FAISS (dense) and BM25 (sparse) indexes.

Usage:
    python -m scripts.ingest          # Ingest all files in ./data/
    python -m scripts.ingest --dir /path/to/pdfs
"""

from __future__ import annotations

import argparse
import logging
import os
import time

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


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def ingest_folder(folder: str, output_dir: str = "data") -> None:
    """
    Ingest all supported documents from a folder.

    Uses IngestManager for hash-based deduplication — unchanged files
    are skipped automatically on re-runs.

    Builds:
    - FAISS vector index (dense embeddings)
    - BM25 index (sparse term frequencies)
    """
    start = time.perf_counter()

    # Determine embedding dimension from first embedding
    vs = LocalVectorStore(dim=1024)
    bm25_chunks: list[dict] = []
    manager = IngestManager()

    files = [
        f
        for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS
    ]

    if not files:
        logger.warning("No supported files found in %s", folder)
        return

    logger.info("Found %d files to ingest in %s", len(files), folder)

    total_chunks = 0
    skipped = 0

    for file_idx, file in enumerate(files, 1):
        path = os.path.join(folder, file)

        # Check if file has changed since last ingestion
        needs_ingest, file_hash, version = manager.should_ingest(path)
        if not needs_ingest:
            logger.info("[%d/%d] Skipping (unchanged): %s", file_idx, len(files), file)
            skipped += 1
            continue

        logger.info("[%d/%d] Ingesting (v%d): %s", file_idx, len(files), version, file)

        try:
            text, metadata = load_document(path)
        except Exception as e:
            logger.error("Failed to load %s: %s", file, e)
            continue

        if not text.strip():
            logger.warning("Empty document: %s — skipping", file)
            continue

        chunks = chunk_text_semantic(text, pages=metadata.get("pages"))
        logger.info("  → %d chunks extracted", len(chunks))

        for i, chunk in enumerate(chunks):
            # Handle both plain string chunks and page-aware dict chunks
            if isinstance(chunk, dict):
                chunk_text = chunk["text"]
                chunk_page = chunk.get("page")
            else:
                chunk_text = chunk
                chunk_page = None

            # Dense embedding for FAISS
            emb = get_embedding(chunk_text)
            meta = {
                **metadata,
                "chunk_id": i,
                "chunk_text": chunk_text,
                "page": chunk_page,
            }
            # Remove raw pages list from per-chunk metadata (too large)
            meta.pop("pages", None)
            vs.upsert(emb, meta)

            # Collect for BM25 index
            bm25_chunks.append(meta)

        total_chunks += len(chunks)

        # Commit to manifest after successful ingestion
        doc_id = f"{file}::v{version}"
        manager.commit(path, doc_id, file_hash)

    # Save FAISS index
    vs.save(output_dir)
    logger.info("Saved FAISS index: %d vectors", vs.index.ntotal)

    # Build and save BM25 index
    bm25 = BM25Retriever()
    bm25.build_index(bm25_chunks)
    bm25.save(output_dir)

    elapsed = time.perf_counter() - start
    logger.info(
        "Ingestion complete: %d files → %d chunks in %.1fs (%d skipped)",
        len(files) - skipped,
        total_chunks,
        elapsed,
        skipped,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FinRAGX document ingestion")
    parser.add_argument(
        "--dir",
        default="./data/",
        help="Directory containing documents to ingest",
    )
    parser.add_argument(
        "--output",
        default="data",
        help="Output directory for indexes",
    )
    args = parser.parse_args()

    ingest_folder(args.dir, args.output)
