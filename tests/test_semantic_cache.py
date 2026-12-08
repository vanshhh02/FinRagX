"""
Tests for the semantic cache module.
"""

import threading
import time
from unittest.mock import patch

import numpy as np
import pytest

from app.semantic_cache import CacheEntry, CacheStats, SemanticCache


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DIM = 4  # Small dimension for fast tests


def _norm(vec: list[float]) -> list[float]:
    """L2-normalize a vector so inner-product == cosine similarity."""
    a = np.array(vec, dtype="float32")
    return (a / np.linalg.norm(a)).tolist()


def _make_response(text: str = "answer") -> dict:
    return {"answer": text, "sources": ["doc.pdf"]}


# ---------------------------------------------------------------------------
# CacheStats unit tests
# ---------------------------------------------------------------------------


class TestCacheStats:
    def test_hit_rate_no_queries(self):
        stats = CacheStats()
        assert stats.hit_rate == 0.0

    def test_hit_rate_with_queries(self):
        stats = CacheStats(hits=3, misses=7, total_queries=10)
        assert stats.hit_rate == pytest.approx(0.3)

    def test_to_dict(self):
        stats = CacheStats(hits=1, misses=2, evictions=0, total_queries=3)
        d = stats.to_dict()
        assert d["hits"] == 1
        assert d["misses"] == 2
        assert d["total_queries"] == 3
        assert "hit_rate" in d


# ---------------------------------------------------------------------------
# SemanticCache tests
# ---------------------------------------------------------------------------


class TestCacheMissOnEmpty:
    """1. Cache miss on empty cache."""

    def test_get_returns_none_on_empty_cache(self):
        cache = SemanticCache(dimension=DIM)
        embedding = _norm([1.0, 0.0, 0.0, 0.0])
        result = cache.get(embedding)
        assert result is None

    def test_stats_record_miss_on_empty(self):
        cache = SemanticCache(dimension=DIM)
        cache.get(_norm([1.0, 0.0, 0.0, 0.0]))
        assert cache.stats.misses == 1
        assert cache.stats.total_queries == 1
        assert cache.stats.hits == 0


class TestCacheHit:
    """2. Cache hit when similar query is stored (above threshold)."""

    def test_identical_embedding_returns_cached(self):
        cache = SemanticCache(dimension=DIM, similarity_threshold=0.90)
        emb = _norm([1.0, 0.0, 0.0, 0.0])
        response = _make_response("cached answer")

        cache.put("What is GDPR?", emb, response)
        result = cache.get(emb)

        assert result is not None
        assert result["answer"] == "cached answer"
        assert result["_cached"] is True
        assert result["_cache_similarity"] >= 0.90

    def test_similar_embedding_above_threshold_is_hit(self):
        cache = SemanticCache(dimension=DIM, similarity_threshold=0.90)
        emb1 = _norm([1.0, 0.0, 0.0, 0.0])
        # Very close vector — cosine similarity will be > 0.90
        emb2 = _norm([1.0, 0.05, 0.0, 0.0])

        cache.put("What is GDPR?", emb1, _make_response("cached"))
        result = cache.get(emb2)

        assert result is not None
        assert cache.stats.hits == 1

    def test_hit_increments_entry_hit_count(self):
        cache = SemanticCache(dimension=DIM, similarity_threshold=0.90)
        emb = _norm([1.0, 0.0, 0.0, 0.0])
        cache.put("query", emb, _make_response())

        cache.get(emb)
        cache.get(emb)

        assert cache.entries[0].hit_count == 2


class TestCacheMissBelowThreshold:
    """3. Cache miss when query is below similarity threshold."""

    def test_dissimilar_embedding_is_miss(self):
        cache = SemanticCache(dimension=DIM, similarity_threshold=0.92)
        emb_stored = _norm([1.0, 0.0, 0.0, 0.0])
        emb_query = _norm([0.0, 0.0, 0.0, 1.0])  # Orthogonal → cosine ≈ 0

        cache.put("query A", emb_stored, _make_response())
        result = cache.get(emb_query)

        assert result is None
        assert cache.stats.misses == 1

    def test_moderately_similar_below_threshold_is_miss(self):
        cache = SemanticCache(dimension=DIM, similarity_threshold=0.99)
        emb_stored = _norm([1.0, 0.0, 0.0, 0.0])
        # Similar but not identical — cosine ~0.95, below 0.99
        emb_query = _norm([1.0, 0.3, 0.0, 0.0])

        cache.put("query", emb_stored, _make_response())
        result = cache.get(emb_query)

        assert result is None


class TestTTLExpiration:
    """4. TTL-based expiration (mock time)."""

    def test_expired_entry_is_missed(self):
        cache = SemanticCache(dimension=DIM, ttl_seconds=60)
        emb = _norm([1.0, 0.0, 0.0, 0.0])

        with patch("app.semantic_cache.time") as mock_time:
            mock_time.time.return_value = 1000.0
            cache.put("query", emb, _make_response())

            # Advance time past TTL
            mock_time.time.return_value = 1000.0 + 61
            result = cache.get(emb)

        assert result is None

    def test_non_expired_entry_is_hit(self):
        cache = SemanticCache(dimension=DIM, ttl_seconds=60)
        emb = _norm([1.0, 0.0, 0.0, 0.0])

        with patch("app.semantic_cache.time") as mock_time:
            mock_time.time.return_value = 1000.0
            cache.put("query", emb, _make_response())

            # Still within TTL
            mock_time.time.return_value = 1000.0 + 30
            result = cache.get(emb)

        assert result is not None

    def test_evict_expired_updates_stats(self):
        cache = SemanticCache(dimension=DIM, ttl_seconds=60)
        emb1 = _norm([1.0, 0.0, 0.0, 0.0])
        emb2 = _norm([0.0, 1.0, 0.0, 0.0])

        with patch("app.semantic_cache.time") as mock_time:
            mock_time.time.return_value = 1000.0
            cache.put("q1", emb1, _make_response("a1"))
            cache.put("q2", emb2, _make_response("a2"))
            assert len(cache.entries) == 2

            # Expire both
            mock_time.time.return_value = 1000.0 + 120
            cache.get(_norm([0.0, 0.0, 1.0, 0.0]))

        assert len(cache.entries) == 0
        assert cache.stats.evictions >= 2


class TestLRUEviction:
    """5. LRU eviction when max_entries exceeded."""

    def test_evicts_when_max_entries_reached(self):
        cache = SemanticCache(dimension=DIM, max_entries=2, similarity_threshold=0.99)

        emb1 = _norm([1.0, 0.0, 0.0, 0.0])
        emb2 = _norm([0.0, 1.0, 0.0, 0.0])
        emb3 = _norm([0.0, 0.0, 1.0, 0.0])

        cache.put("q1", emb1, _make_response("a1"))
        cache.put("q2", emb2, _make_response("a2"))
        # Third insert triggers eviction of LRU entry
        cache.put("q3", emb3, _make_response("a3"))

        assert len(cache.entries) == 2
        assert cache.stats.evictions >= 1

    def test_evicts_least_hit_entry(self):
        cache = SemanticCache(dimension=DIM, max_entries=2, similarity_threshold=0.99)

        emb1 = _norm([1.0, 0.0, 0.0, 0.0])
        emb2 = _norm([0.0, 1.0, 0.0, 0.0])

        cache.put("q1", emb1, _make_response("a1"))
        cache.put("q2", emb2, _make_response("a2"))

        # Hit q2 so q1 has fewer hits → q1 is the LRU candidate
        cache.get(emb2)

        emb3 = _norm([0.0, 0.0, 1.0, 0.0])
        cache.put("q3", emb3, _make_response("a3"))

        remaining_queries = [e.query for e in cache.entries]
        assert "q1" not in remaining_queries
        assert "q2" in remaining_queries

    def test_cache_size_never_exceeds_max(self):
        cache = SemanticCache(dimension=DIM, max_entries=3)
        for i in range(10):
            vec = [0.0] * DIM
            vec[i % DIM] = 1.0
            cache.put(f"q{i}", _norm(vec), _make_response(f"a{i}"))
        assert len(cache.entries) <= 3


class TestGetStats:
    """6. get_stats() returns correct counts."""

    def test_initial_stats(self):
        cache = SemanticCache(dimension=DIM, ttl_seconds=300, max_entries=100)
        stats = cache.get_stats()
        assert stats["hits"] == 0
        assert stats["misses"] == 0
        assert stats["evictions"] == 0
        assert stats["total_queries"] == 0
        assert stats["size"] == 0
        assert stats["max_entries"] == 100
        assert stats["ttl_seconds"] == 300
        assert stats["similarity_threshold"] == 0.92

    def test_stats_after_operations(self):
        cache = SemanticCache(dimension=DIM, similarity_threshold=0.90)
        emb = _norm([1.0, 0.0, 0.0, 0.0])

        cache.put("q1", emb, _make_response())
        cache.get(emb)  # hit
        cache.get(_norm([0.0, 0.0, 0.0, 1.0]))  # miss (orthogonal)

        stats = cache.get_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["total_queries"] == 2
        assert stats["size"] == 1
        assert stats["hit_rate"] == pytest.approx(0.5)

    def test_stats_include_config_fields(self):
        cache = SemanticCache(
            dimension=DIM, similarity_threshold=0.85,
            ttl_seconds=120, max_entries=50,
        )
        stats = cache.get_stats()
        assert stats["similarity_threshold"] == 0.85
        assert stats["ttl_seconds"] == 120
        assert stats["max_entries"] == 50


class TestClear:
    """7. clear() empties the cache."""

    def test_clear_removes_entries(self):
        cache = SemanticCache(dimension=DIM)
        cache.put("q1", _norm([1.0, 0.0, 0.0, 0.0]), _make_response())
        cache.put("q2", _norm([0.0, 1.0, 0.0, 0.0]), _make_response())
        assert len(cache.entries) == 2

        cache.clear()

        assert len(cache.entries) == 0
        assert cache.index.ntotal == 0

    def test_clear_then_get_is_miss(self):
        cache = SemanticCache(dimension=DIM, similarity_threshold=0.90)
        emb = _norm([1.0, 0.0, 0.0, 0.0])
        cache.put("q", emb, _make_response())
        cache.clear()

        result = cache.get(emb)
        assert result is None

    def test_clear_does_not_reset_stats(self):
        """Stats survive a clear; only entries are removed."""
        cache = SemanticCache(dimension=DIM, similarity_threshold=0.90)
        emb = _norm([1.0, 0.0, 0.0, 0.0])
        cache.put("q", emb, _make_response())
        cache.get(emb)  # +1 hit

        cache.clear()

        stats = cache.get_stats()
        assert stats["hits"] == 1
        assert stats["size"] == 0


class TestThreadSafety:
    """8. Thread safety — basic concurrent access test."""

    def test_concurrent_puts(self):
        cache = SemanticCache(dimension=DIM, max_entries=200)
        errors: list[Exception] = []

        def _put_batch(start: int) -> None:
            try:
                for i in range(start, start + 20):
                    vec = [float(i), float(i + 1), float(i + 2), float(i + 3)]
                    cache.put(f"q{i}", _norm(vec), _make_response(f"a{i}"))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_put_batch, args=(i * 20,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert not errors, f"Thread errors: {errors}"
        assert len(cache.entries) <= 200

    def test_concurrent_gets_and_puts(self):
        cache = SemanticCache(dimension=DIM, similarity_threshold=0.90)
        emb = _norm([1.0, 0.0, 0.0, 0.0])
        cache.put("seed", emb, _make_response("seed"))

        errors: list[Exception] = []

        def _reader() -> None:
            try:
                for _ in range(20):
                    cache.get(emb)
            except Exception as exc:
                errors.append(exc)

        def _writer() -> None:
            try:
                for i in range(20):
                    vec = [float(i), float(i + 1), float(i + 2), float(i + 3)]
                    cache.put(f"w{i}", _norm(vec), _make_response(f"w{i}"))
            except Exception as exc:
                errors.append(exc)

        threads = (
            [threading.Thread(target=_reader) for _ in range(3)]
            + [threading.Thread(target=_writer) for _ in range(2)]
        )
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert not errors, f"Thread errors: {errors}"
        # Stats should reflect all operations
        assert cache.stats.total_queries >= 60  # 3 readers × 20 gets


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_put_rejected_response_is_not_cached(self):
        cache = SemanticCache(dimension=DIM)
        emb = _norm([1.0, 0.0, 0.0, 0.0])
        cache.put("q", emb, {"answer": "no", "rejected": True})
        assert len(cache.entries) == 0

    def test_put_then_immediate_get_matches(self):
        cache = SemanticCache(dimension=DIM, similarity_threshold=0.90)
        emb = _norm([0.5, 0.5, 0.5, 0.5])
        resp = _make_response("hello")
        cache.put("q", emb, resp)
        result = cache.get(emb)
        assert result is not None
        assert result["answer"] == "hello"

    def test_multiple_entries_returns_best_match(self):
        cache = SemanticCache(dimension=DIM, similarity_threshold=0.80)

        emb_a = _norm([1.0, 0.0, 0.0, 0.0])
        emb_b = _norm([0.0, 1.0, 0.0, 0.0])

        cache.put("qA", emb_a, _make_response("A"))
        cache.put("qB", emb_b, _make_response("B"))

        # Query close to emb_a
        result = cache.get(_norm([1.0, 0.05, 0.0, 0.0]))
        assert result is not None
        assert result["answer"] == "A"
