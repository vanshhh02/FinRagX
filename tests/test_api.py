"""
Tests for the FastAPI endpoints.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from app.api import app


client = TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_ok(self):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["service"] == "FinRAGX"
        assert "version" in data


class TestMetricsEndpoint:
    def test_metrics_returns_data(self):
        response = client.get("/metrics")
        assert response.status_code == 200
        data = response.json()
        assert "total_queries" in data
        assert "accepted" in data
        assert "rejected" in data
        assert "avg_latency_ms" in data


class TestAskEndpoint:
    @patch("app.api._rag")
    def test_ask_accepted_response(self, mock_rag):
        mock_rag.run.return_value = {
            "rejected": False,
            "answer": "GDPR Article 32 requires encryption.",
            "confidence": 0.85,
            "sources": ["gdpr.pdf"],
            "citations": [
                {
                    "ref": "[1]",
                    "document": "gdpr.pdf",
                    "chunk_id": 0,
                    "score": 0.9,
                    "excerpt": "Article 32 text",
                    "page": None,
                }
            ],
            "intent": "factual",
            "latency_ms": 1234.5,
            "reason": None,
        }

        response = client.post("/ask", json={"query": "What about encryption?"})
        assert response.status_code == 200
        data = response.json()
        assert data["rejected"] is False
        assert "encryption" in data["answer"].lower()
        assert data["confidence"] > 0

    @patch("app.api._rag")
    def test_ask_rejected_response(self, mock_rag):
        mock_rag.run.return_value = {
            "rejected": True,
            "answer": None,
            "confidence": 0.0,
            "sources": [],
            "citations": [],
            "intent": "out_of_scope",
            "latency_ms": 50.0,
            "reason": "Out of scope",
        }

        response = client.post("/ask", json={"query": "Tell me the weather"})
        assert response.status_code == 200
        data = response.json()
        assert data["rejected"] is True
        assert data["answer"] is None

    def test_ask_empty_query_rejected(self):
        response = client.post("/ask", json={"query": ""})
        assert response.status_code == 422  # Pydantic validation error

    def test_ask_missing_query_field(self):
        response = client.post("/ask", json={})
        assert response.status_code == 422


class TestAskStreamEndpoint:
    @patch("app.api._rag")
    def test_stream_returns_sse_events(self, mock_rag):
        mock_rag.run.return_value = {
            "rejected": False,
            "answer": "Streaming answer about GDPR.",
            "confidence": 0.82,
            "sources": ["gdpr.pdf"],
            "citations": [
                {
                    "ref": "[1]",
                    "document": "gdpr.pdf",
                    "chunk_id": 0,
                    "score": 0.88,
                    "excerpt": "Article 32",
                    "page": None,
                }
            ],
            "intent": "factual",
            "latency_ms": 900.0,
            "reason": None,
            "_trace": {
                "stages": {
                    "guardrails": {"duration_ms": 1.2, "status": "ok"},
                    "retrieval_sub_0": {"duration_ms": 50.0, "status": "ok"},
                }
            },
        }

        response = client.post("/ask/stream", json={"query": "What about encryption?"})
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")

        # Parse SSE events from the response body
        body = response.text
        assert "event: stage" in body
        assert "event: result" in body

    @patch("app.api._rag")
    def test_stream_rejected_response(self, mock_rag):
        mock_rag.run.return_value = {
            "rejected": True,
            "answer": None,
            "confidence": 0.0,
            "sources": [],
            "citations": [],
            "intent": "out_of_scope",
            "latency_ms": 30.0,
            "reason": "Out of scope",
            "_trace": {"stages": {}},
        }

        response = client.post("/ask/stream", json={"query": "What is the weather?"})
        assert response.status_code == 200
        body = response.text
        assert "event: result" in body
        assert "Out of scope" in body

    def test_stream_empty_query_rejected(self):
        response = client.post("/ask/stream", json={"query": ""})
        assert response.status_code == 422


class TestIngestEndpoint:
    def test_ingest_unsupported_file_type(self):
        import io

        file_content = io.BytesIO(b"not a real file")
        response = client.post(
            "/ingest",
            files={"file": ("test.xyz", file_content, "application/octet-stream")},
        )
        assert response.status_code == 400
        assert "Unsupported file type" in response.json()["detail"]

    @patch("app.api._rag")
    def test_ingest_txt_file(self, mock_rag):
        import io

        from unittest.mock import patch as _patch

        file_content = io.BytesIO(b"This is a test document with enough content for chunking. " * 10)

        with _patch("app.ingest.ingest_manager.IngestManager") as mock_mgr_cls, \
             _patch("app.ingest.loaders.load_document") as mock_load, \
             _patch("app.ingest.chunker.chunk_text_semantic") as mock_chunk, \
             _patch("app.ingest.embedder.get_embedding") as mock_embed, \
             _patch("app.ingest.vector_store.LocalVectorStore") as mock_vs_cls, \
             _patch("app.retriever.BM25Retriever") as mock_bm25_cls:

            # Mock IngestManager
            mock_mgr = MagicMock()
            mock_mgr.should_ingest.return_value = (True, "abc123", 1)
            mock_mgr_cls.return_value = mock_mgr

            # Mock document processing
            mock_load.return_value = ("Test content " * 50, {"filename": "test.txt"})
            mock_chunk.return_value = ["chunk 1", "chunk 2", "chunk 3"]
            mock_embed.return_value = [0.1] * 1024

            # Mock vector store
            mock_vs = MagicMock()
            mock_vs_cls.load.return_value = mock_vs

            # Mock BM25
            mock_bm25 = MagicMock()
            mock_bm25.corpus_meta = []
            mock_bm25_cls.load.return_value = mock_bm25

            response = client.post(
                "/ingest",
                files={"file": ("test.txt", file_content, "text/plain")},
            )

            assert response.status_code == 200
            data = response.json()
            assert data["success"] is True
            assert data["chunks_added"] == 3
            assert data["filename"] == "test.txt"
