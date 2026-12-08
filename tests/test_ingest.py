"""
Tests for the ingestion modules: embedder, hasher, manifest, ingest_manager, vector_store.
"""

import hashlib
import json
import os
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import faiss
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Embedder tests
# ---------------------------------------------------------------------------

class TestEmbedder:
    """Tests for app.ingest.embedder (SentenceTransformer is mocked)."""

    @pytest.fixture(autouse=True)
    def _mock_model(self):
        """Patch the module-level SentenceTransformer so no real model loads."""
        fake_model = MagicMock()
        # Return a deterministic numpy array every time encode() is called
        fake_model.encode.return_value = np.random.default_rng(42).random(1024).astype("float32")

        with patch.dict("sys.modules", {"sentence_transformers": MagicMock()}):
            with patch("app.ingest.embedder.model", fake_model):
                self.fake_model = fake_model
                # Import inside the patch so module-level code doesn't blow up
                from app.ingest.embedder import get_embedding, get_query_embedding
                self.get_embedding = get_embedding
                self.get_query_embedding = get_query_embedding
                yield

    def test_get_embedding_returns_list_of_floats(self):
        result = self.get_embedding("some text")
        assert isinstance(result, list)
        assert all(isinstance(v, float) for v in result)

    def test_get_embedding_uses_passage_prefix_by_default(self):
        self.get_embedding("hello world")
        call_args = self.fake_model.encode.call_args
        formatted_text = call_args[0][0]
        assert formatted_text.startswith("passage: ")

    def test_get_query_embedding_uses_query_prefix(self):
        self.get_query_embedding("find revenue")
        call_args = self.fake_model.encode.call_args
        formatted_text = call_args[0][0]
        assert formatted_text.startswith("query: ")

    def test_get_embedding_with_explicit_prefix(self):
        self.get_embedding("custom text", prefix="custom")
        call_args = self.fake_model.encode.call_args
        formatted_text = call_args[0][0]
        assert formatted_text.startswith("custom: ")

    def test_get_embedding_passes_normalize_flag(self):
        self.get_embedding("normalize test")
        call_args = self.fake_model.encode.call_args
        assert call_args[1].get("normalize_embeddings") is True


# ---------------------------------------------------------------------------
# Hasher tests
# ---------------------------------------------------------------------------

class TestHasher:
    """Tests for app.ingest.hasher."""

    def test_hash_file_returns_sha256_hex(self, tmp_path):
        from app.ingest.hasher import hash_file

        p = tmp_path / "sample.txt"
        p.write_bytes(b"hello world")
        result = hash_file(str(p))

        expected = hashlib.sha256(b"hello world").hexdigest()
        assert result == expected
        # SHA-256 hex digest is always 64 characters
        assert len(result) == 64

    def test_same_content_produces_same_hash(self, tmp_path):
        from app.ingest.hasher import hash_file

        p1 = tmp_path / "a.txt"
        p2 = tmp_path / "b.txt"
        p1.write_bytes(b"identical content")
        p2.write_bytes(b"identical content")

        assert hash_file(str(p1)) == hash_file(str(p2))

    def test_different_content_produces_different_hash(self, tmp_path):
        from app.ingest.hasher import hash_file

        p1 = tmp_path / "a.txt"
        p2 = tmp_path / "b.txt"
        p1.write_bytes(b"content A")
        p2.write_bytes(b"content B")

        assert hash_file(str(p1)) != hash_file(str(p2))


# ---------------------------------------------------------------------------
# Manifest tests
# ---------------------------------------------------------------------------

class TestManifest:
    """Tests for app.ingest.manifest.IngestManifest."""

    def test_empty_manifest_returns_none(self, tmp_path):
        from app.ingest.manifest import IngestManifest

        manifest = IngestManifest(path=str(tmp_path / "manifest.json"))
        assert manifest.get("nonexistent.pdf") is None

    def test_update_creates_new_record(self, tmp_path):
        from app.ingest.manifest import IngestManifest

        manifest = IngestManifest(path=str(tmp_path / "manifest.json"))
        version = manifest.update("report.pdf", "doc-001", "abc123hash")

        assert version == 1
        record = manifest.get("report.pdf")
        assert record is not None
        assert record["doc_id"] == "doc-001"
        assert record["hash"] == "abc123hash"
        assert record["version"] == 1

    def test_update_increments_version(self, tmp_path):
        from app.ingest.manifest import IngestManifest

        manifest = IngestManifest(path=str(tmp_path / "manifest.json"))
        v1 = manifest.update("report.pdf", "doc-001", "hash_v1")
        v2 = manifest.update("report.pdf", "doc-001", "hash_v2")
        v3 = manifest.update("report.pdf", "doc-001", "hash_v3")

        assert v1 == 1
        assert v2 == 2
        assert v3 == 3
        assert manifest.get("report.pdf")["version"] == 3

    def test_save_load_roundtrip(self, tmp_path):
        from app.ingest.manifest import IngestManifest

        manifest_path = str(tmp_path / "manifest.json")
        manifest = IngestManifest(path=manifest_path)
        manifest.update("file_a.pdf", "doc-a", "hash_a")
        manifest.update("file_b.pdf", "doc-b", "hash_b")

        # Load a fresh instance from the same file
        loaded = IngestManifest(path=manifest_path)
        assert loaded.get("file_a.pdf")["doc_id"] == "doc-a"
        assert loaded.get("file_b.pdf")["doc_id"] == "doc-b"
        assert loaded.get("file_a.pdf")["version"] == 1

    def test_uses_timezone_aware_datetime(self, tmp_path):
        from app.ingest.manifest import IngestManifest

        manifest = IngestManifest(path=str(tmp_path / "manifest.json"))
        manifest.update("tz.pdf", "doc-tz", "tz_hash")
        record = manifest.get("tz.pdf")

        # The ISO timestamp should parse and carry UTC tzinfo (not naive)
        ts = datetime.fromisoformat(record["last_ingested"])
        assert ts.tzinfo is not None


# ---------------------------------------------------------------------------
# IngestManager tests
# ---------------------------------------------------------------------------

class TestIngestManager:
    """Tests for app.ingest.ingest_manager.IngestManager."""

    @pytest.fixture()
    def manager(self, tmp_path):
        """Return an IngestManager backed by a tmp manifest."""
        with patch("app.ingest.ingest_manager.IngestManifest") as MockManifest:
            from app.ingest.manifest import IngestManifest

            real_manifest = IngestManifest(path=str(tmp_path / "manifest.json"))
            MockManifest.return_value = real_manifest

            from app.ingest.ingest_manager import IngestManager

            mgr = IngestManager()
            yield mgr

    def test_should_ingest_new_file(self, manager, tmp_path):
        p = tmp_path / "new_report.pdf"
        p.write_bytes(b"brand new content")

        should, file_hash, version = manager.should_ingest(str(p))
        assert should is True
        assert version == 1
        assert len(file_hash) == 64  # SHA-256 hex

    def test_should_ingest_changed_file(self, manager, tmp_path):
        p = tmp_path / "report.pdf"
        p.write_bytes(b"original content")

        # First ingest
        should, file_hash, _ = manager.should_ingest(str(p))
        assert should is True
        manager.commit(str(p), "doc-1", file_hash)

        # Change the file
        p.write_bytes(b"updated content")
        should, file_hash, version = manager.should_ingest(str(p))
        assert should is True
        assert version == 2

    def test_should_ingest_unchanged_file(self, manager, tmp_path):
        p = tmp_path / "report.pdf"
        p.write_bytes(b"same content")

        # First ingest + commit
        should, file_hash, _ = manager.should_ingest(str(p))
        assert should is True
        manager.commit(str(p), "doc-1", file_hash)

        # Same file again
        should, file_hash, version = manager.should_ingest(str(p))
        assert should is False
        assert version == 1

    def test_commit_updates_manifest(self, manager, tmp_path):
        p = tmp_path / "data.pdf"
        p.write_bytes(b"data bytes")

        _, file_hash, _ = manager.should_ingest(str(p))
        version = manager.commit(str(p), "doc-data", file_hash)

        assert version == 1
        record = manager.manifest.get("data.pdf")
        assert record["doc_id"] == "doc-data"
        assert record["hash"] == file_hash


# ---------------------------------------------------------------------------
# VectorStore tests
# ---------------------------------------------------------------------------

class TestVectorStore:
    """Tests for app.ingest.vector_store.LocalVectorStore."""

    DIM = 8  # Use small dimension for fast tests

    def _random_vec(self, seed=0):
        rng = np.random.default_rng(seed)
        vec = rng.random(self.DIM).astype("float32")
        # Normalize so inner-product ≈ cosine similarity
        return (vec / np.linalg.norm(vec)).tolist()

    def test_upsert_and_query(self):
        from app.ingest.vector_store import LocalVectorStore

        store = LocalVectorStore(dim=self.DIM)
        v1 = self._random_vec(seed=1)
        v2 = self._random_vec(seed=2)

        store.upsert(v1, {"chunk_text": "first chunk", "filename": "a.pdf"})
        store.upsert(v2, {"chunk_text": "second chunk", "filename": "b.pdf"})

        results = store.query(v1, top_k=2)
        assert len(results) == 2
        # The closest match to v1 should be v1 itself
        assert results[0]["metadata"]["chunk_text"] == "first chunk"
        assert isinstance(results[0]["score"], float)

    def test_save_and_load_roundtrip(self, tmp_path):
        from app.ingest.vector_store import LocalVectorStore

        store = LocalVectorStore(dim=self.DIM)
        v = self._random_vec(seed=42)
        store.upsert(v, {"chunk_text": "persist me", "filename": "c.pdf"})

        save_dir = str(tmp_path / "vs_data")
        store.save(path=save_dir)

        loaded = LocalVectorStore.load(path=save_dir)
        assert loaded.dim == self.DIM
        results = loaded.query(v, top_k=1)
        assert len(results) == 1
        assert results[0]["metadata"]["chunk_text"] == "persist me"

    def test_empty_store_returns_empty_results(self):
        from app.ingest.vector_store import LocalVectorStore

        store = LocalVectorStore(dim=self.DIM)
        results = store.query(self._random_vec(), top_k=5)
        assert results == []
