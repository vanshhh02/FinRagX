"""
FinRAGX FastAPI REST API.

Provides:
- POST /ask — main RAG endpoint with structured response
- POST /ask/stream — SSE streaming variant for progressive delivery
- POST /ingest — trigger document ingestion (file upload)
- GET /health — service health check
- GET /metrics — basic pipeline metrics
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.config import get_config
from app.middleware import RateLimitMiddleware, TimingMiddleware, verify_api_key
from app.rag import RAGPipeline

logger = logging.getLogger(__name__)

# Global pipeline instance (initialized at startup)
_rag: RAGPipeline | None = None
_metrics: dict[str, Any] = {
    "total_queries": 0,
    "accepted": 0,
    "rejected": 0,
    "avg_latency_ms": 0.0,
    "start_time": None,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    global _rag
    logger.info("Loading RAG pipeline...")
    _rag = RAGPipeline(top_k=5)
    _metrics["start_time"] = time.time()
    logger.info("FinRAGX API ready")
    yield
    logger.info("Shutting down FinRAGX API")


# ------------------------------
# App Init
# ------------------------------

app = FastAPI(
    title="FinRAGX API",
    description="Enterprise Hybrid RAG Backend with multi-agent validation, "
    "hybrid retrieval, and provenance tracking.",
    version=get_config().version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Production middleware — timing headers and per-IP rate limiting
_cfg = get_config()
app.add_middleware(TimingMiddleware)
app.add_middleware(
    RateLimitMiddleware,
    max_requests=_cfg.rate_limit_max_requests,
    window_seconds=_cfg.rate_limit_window_seconds,
)


# ------------------------------
# Request / Response Schemas
# ------------------------------


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User query")


class CitationItem(BaseModel):
    ref: str
    document: str
    chunk_id: int
    score: float
    excerpt: str
    page: int | None = None


class AskResponse(BaseModel):
    rejected: bool
    answer: str | None
    confidence: float
    sources: list[str]
    citations: list[CitationItem]
    intent: str | None = None
    latency_ms: float | None = None
    reason: str | None = None


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    uptime_seconds: float | None = None


class MetricsResponse(BaseModel):
    total_queries: int
    accepted: int
    rejected: int
    avg_latency_ms: float
    uptime_seconds: float | None = None


# ------------------------------
# Health Check
# ------------------------------


@app.get("/health", response_model=HealthResponse)
def health():
    uptime = None
    if _metrics["start_time"]:
        uptime = round(time.time() - _metrics["start_time"], 1)
    return {
        "status": "ok",
        "service": "FinRAGX",
        "version": get_config().version,
        "uptime_seconds": uptime,
    }


# ------------------------------
# Metrics
# ------------------------------


@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    uptime = None
    if _metrics["start_time"]:
        uptime = round(time.time() - _metrics["start_time"], 1)
    return {**_metrics, "uptime_seconds": uptime}


# ------------------------------
# Main RAG Endpoint
# ------------------------------


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, _key: str | None = Depends(verify_api_key)):
    if _rag is None:
        raise HTTPException(status_code=503, detail="Pipeline not ready")

    result = _rag.run(req.query)

    # Update metrics
    _metrics["total_queries"] += 1
    if result.get("rejected"):
        _metrics["rejected"] += 1
    else:
        _metrics["accepted"] += 1

    latency = result.get("latency_ms", 0.0)
    n = _metrics["total_queries"]
    _metrics["avg_latency_ms"] = round(
        ((_metrics["avg_latency_ms"] * (n - 1)) + latency) / n, 1
    )

    # Build response
    if result.get("rejected"):
        return AskResponse(
            rejected=True,
            answer=None,
            confidence=0.0,
            sources=[],
            citations=[],
            intent=result.get("intent"),
            latency_ms=latency,
            reason=result.get("reason", "Rejected"),
        )

    return AskResponse(
        rejected=False,
        answer=result["answer"],
        confidence=result["confidence"],
        sources=result["sources"],
        citations=[CitationItem(**c) for c in result.get("citations", [])],
        intent=result.get("intent"),
        latency_ms=latency,
        reason=None,
    )


# ------------------------------
# SSE Streaming RAG Endpoint
# ------------------------------


class StreamAskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User query")


@app.post("/ask/stream")
def ask_stream(req: StreamAskRequest, _key: str | None = Depends(verify_api_key)):
    """
    SSE streaming variant of /ask.

    Emits events progressively as each pipeline stage completes:
      - stage: Pipeline stage progress updates
      - result: Final complete response (same schema as /ask)
      - error: If the pipeline fails

    This reduces perceived latency — the client sees progress immediately
    rather than waiting for the full pipeline to complete.
    """
    if _rag is None:
        raise HTTPException(status_code=503, detail="Pipeline not ready")

    def event_generator():
        start_time = time.perf_counter()

        # Emit stage updates as the pipeline progresses
        yield {
            "event": "stage",
            "data": json.dumps({"stage": "started", "query": req.query[:100]}),
        }

        try:
            result = _rag.run(req.query)

            # Update metrics
            _metrics["total_queries"] += 1
            if result.get("rejected"):
                _metrics["rejected"] += 1
            else:
                _metrics["accepted"] += 1

            latency = result.get("latency_ms", 0.0)
            n = _metrics["total_queries"]
            _metrics["avg_latency_ms"] = round(
                ((_metrics["avg_latency_ms"] * (n - 1)) + latency) / n, 1
            )

            # Emit trace stages if available
            trace = result.get("_trace", {})
            for stage_name, stage_info in trace.get("stages", {}).items():
                yield {
                    "event": "stage",
                    "data": json.dumps({
                        "stage": stage_name,
                        "duration_ms": stage_info.get("duration_ms"),
                        "status": stage_info.get("status"),
                    }),
                }

            # Build final response (same schema as /ask)
            if result.get("rejected"):
                response = {
                    "rejected": True,
                    "answer": None,
                    "confidence": 0.0,
                    "sources": [],
                    "citations": [],
                    "intent": result.get("intent"),
                    "latency_ms": latency,
                    "reason": result.get("reason", "Rejected"),
                }
            else:
                response = {
                    "rejected": False,
                    "answer": result["answer"],
                    "confidence": result["confidence"],
                    "sources": result["sources"],
                    "citations": result.get("citations", []),
                    "intent": result.get("intent"),
                    "latency_ms": latency,
                    "reason": None,
                }

            yield {
                "event": "result",
                "data": json.dumps(response),
            }

        except Exception as e:
            logger.exception("Streaming pipeline error")
            yield {
                "event": "error",
                "data": json.dumps({"error": str(e)}),
            }

    return EventSourceResponse(event_generator())


# ------------------------------
# Document Ingestion Endpoint
# ------------------------------

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class IngestResponse(BaseModel):
    success: bool
    filename: str
    chunks_added: int
    version: int
    message: str


@app.post("/ingest", response_model=IngestResponse)
def ingest(
    file: UploadFile = File(..., description="PDF, DOCX, or TXT file to ingest"),
    _key: str | None = Depends(verify_api_key),
):
    """
    Ingest a single document into the FAISS + BM25 indexes.

    Supports PDF, DOCX, and TXT files. Uses hash-based deduplication —
    re-uploading an unchanged file is a no-op.
    """
    # Validate file extension
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    cfg = get_config()

    # Save uploaded file to temp location
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            content = file.file.read()
            tmp.write(content)
            tmp_path = tmp.name
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {e}")

    try:
        from app.ingest.chunker import chunk_text_semantic
        from app.ingest.embedder import get_embedding
        from app.ingest.ingest_manager import IngestManager
        from app.ingest.loaders import load_document
        from app.ingest.vector_store import LocalVectorStore
        from app.retriever import BM25Retriever

        # Check deduplication
        manager = IngestManager()
        needs_ingest, file_hash, version = manager.should_ingest(tmp_path)

        if not needs_ingest:
            return IngestResponse(
                success=True,
                filename=file.filename or "unknown",
                chunks_added=0,
                version=version,
                message="File unchanged since last ingestion — skipped.",
            )

        # Load and chunk document
        text, metadata = load_document(tmp_path)
        metadata["filename"] = file.filename or "unknown"

        if not text.strip():
            raise HTTPException(status_code=400, detail="Document is empty or unreadable.")

        chunks = chunk_text_semantic(text, pages=metadata.get("pages"))

        # Load existing indexes
        index_dir = cfg.data_dir
        try:
            vs = LocalVectorStore.load(index_dir)
            bm25 = BM25Retriever.load(index_dir)
        except FileNotFoundError:
            vs = LocalVectorStore(dim=cfg.embedding.dimension)
            bm25 = BM25Retriever()
            bm25.corpus_meta = []

        # Embed and index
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

        # Save indexes
        vs.save(index_dir)
        all_bm25_chunks = bm25.corpus_meta + new_bm25_chunks
        bm25.build_index(all_bm25_chunks)
        bm25.save(index_dir)

        # Commit to manifest
        doc_id = f"{file.filename}::v{version}"
        manager.commit(tmp_path, doc_id, file_hash)

        # Reload retriever in the pipeline so new docs are searchable immediately
        if _rag is not None:
            _rag.retriever = __import__(
                "app.hierarchical_retriever", fromlist=["HierarchicalRetriever"]
            ).HierarchicalRetriever()

        logger.info("Ingested %s: %d chunks (v%d)", file.filename, len(chunks), version)

        return IngestResponse(
            success=True,
            filename=file.filename or "unknown",
            chunks_added=len(chunks),
            version=version,
            message=f"Successfully ingested {len(chunks)} chunks.",
        )

    finally:
        # Clean up temp file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ------------------------------
# Run locally
# ------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=True)
