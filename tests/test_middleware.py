"""
Tests for the middleware stack: API key auth, rate limiting, and timing.
"""

import time

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

from app.middleware import (
    RateLimitMiddleware,
    TimingMiddleware,
    TokenBucket,
    verify_api_key,
)


# ------------------------------------------------------------------
# Helpers: build a lightweight FastAPI app wired with the middleware
# ------------------------------------------------------------------


def _make_app(
    rate_limit_max: int = 30,
    rate_limit_window: int = 60,
    include_rate_limit: bool = True,
    include_timing: bool = True,
) -> FastAPI:
    """Create a minimal FastAPI app with middleware applied for testing."""
    test_app = FastAPI()

    if include_timing:
        test_app.add_middleware(TimingMiddleware)
    if include_rate_limit:
        test_app.add_middleware(
            RateLimitMiddleware,
            max_requests=rate_limit_max,
            window_seconds=rate_limit_window,
        )

    @test_app.get("/test", dependencies=[Depends(verify_api_key)])
    async def _test_route():
        return {"message": "ok"}

    @test_app.get("/health")
    async def _health():
        return {"status": "ok"}

    @test_app.get("/docs")
    async def _docs():
        return {"docs": True}

    @test_app.get("/openapi.json")
    async def _openapi():
        return {"openapi": "3.0"}

    return test_app


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


def _mock_config(api_key: str = "") -> MagicMock:
    """Return a mock AppConfig with the given api_key."""
    cfg = MagicMock()
    cfg.api_key = api_key
    return cfg


# ------------------------------------------------------------------
# 1-4  API Key Authentication
# ------------------------------------------------------------------


class TestVerifyApiKey:
    """Tests for the verify_api_key dependency."""

    @patch("app.middleware.get_config")
    def test_auth_disabled_allows_access(self, mock_get_config):
        """When api_key is empty in config, any request should pass."""
        mock_get_config.return_value = _mock_config(api_key="")
        app = _make_app(include_rate_limit=False)
        client = TestClient(app)

        response = client.get("/test")
        assert response.status_code == 200
        assert response.json() == {"message": "ok"}

    @patch("app.middleware.get_config")
    def test_valid_key_allows_access(self, mock_get_config):
        """Supplying the correct X-API-Key should return 200."""
        mock_get_config.return_value = _mock_config(api_key="secret-key-123")
        app = _make_app(include_rate_limit=False)
        client = TestClient(app)

        response = client.get("/test", headers={"X-API-Key": "secret-key-123"})
        assert response.status_code == 200
        assert response.json() == {"message": "ok"}

    @patch("app.middleware.get_config")
    def test_missing_key_returns_401(self, mock_get_config):
        """If auth is enabled but no key is sent, expect 401."""
        mock_get_config.return_value = _mock_config(api_key="secret-key-123")
        app = _make_app(include_rate_limit=False)
        client = TestClient(app, raise_server_exceptions=False)

        response = client.get("/test")  # no header
        assert response.status_code == 401
        assert "Missing API key" in response.json()["detail"]

    @patch("app.middleware.get_config")
    def test_invalid_key_returns_403(self, mock_get_config):
        """If the key doesn't match, expect 403."""
        mock_get_config.return_value = _mock_config(api_key="secret-key-123")
        app = _make_app(include_rate_limit=False)
        client = TestClient(app, raise_server_exceptions=False)

        response = client.get("/test", headers={"X-API-Key": "wrong-key"})
        assert response.status_code == 403
        assert "Invalid API key" in response.json()["detail"]


# ------------------------------------------------------------------
# 5-7  TokenBucket unit tests
# ------------------------------------------------------------------


class TestTokenBucket:
    """Direct unit tests for the TokenBucket dataclass."""

    def test_consume_succeeds_when_tokens_available(self):
        """consume() should return True and decrement tokens."""
        bucket = TokenBucket(
            tokens=5.0, last_refill=time.time(), max_tokens=5.0, refill_rate=1.0
        )
        assert bucket.consume() is True
        # After consuming, tokens should be less than 5 (started at 5, consumed 1)
        assert bucket.tokens < 5.0

    def test_consume_multiple_until_exhaustion(self):
        """Consuming all tokens should eventually return False."""
        bucket = TokenBucket(
            tokens=3.0, last_refill=time.time(), max_tokens=3.0, refill_rate=0.0
        )

        assert bucket.consume() is True
        assert bucket.consume() is True
        assert bucket.consume() is True
        # Bucket exhausted (refill_rate=0 so no replenishment)
        assert bucket.consume() is False

    def test_exhaustion_returns_false(self):
        """A bucket with 0 tokens and no refill should immediately fail."""
        bucket = TokenBucket(
            tokens=0.0, last_refill=time.time(), max_tokens=5.0, refill_rate=0.0
        )
        assert bucket.consume() is False

    @patch("app.middleware.time")
    def test_refill_after_time_elapsed(self, mock_time):
        """Tokens should refill based on elapsed time and refill_rate."""
        start = 1000.0
        mock_time.time.return_value = start

        bucket = TokenBucket(
            tokens=0.0, last_refill=start, max_tokens=10.0, refill_rate=2.0
        )

        # Advance 5 seconds → should refill 10 tokens (2/s * 5s)
        mock_time.time.return_value = start + 5.0
        assert bucket.consume() is True
        # After refill of 10 (capped to max 10) minus 1 consumed = 9
        assert bucket.tokens == pytest.approx(9.0, abs=0.1)

    @patch("app.middleware.time")
    def test_refill_capped_at_max(self, mock_time):
        """Refill should not exceed max_tokens."""
        start = 1000.0
        mock_time.time.return_value = start

        bucket = TokenBucket(
            tokens=4.0, last_refill=start, max_tokens=5.0, refill_rate=10.0
        )

        # Advance 100 seconds → would add 1000 but max is 5
        mock_time.time.return_value = start + 100.0
        assert bucket.consume() is True
        assert bucket.tokens == pytest.approx(4.0, abs=0.1)


# ------------------------------------------------------------------
# 8-9  RateLimitMiddleware
# ------------------------------------------------------------------


class TestRateLimitMiddleware:
    """Integration tests for the RateLimitMiddleware."""

    @patch("app.middleware.get_config")
    def test_basic_request_passes(self, mock_get_config):
        """A normal request should pass through and include rate-limit header."""
        mock_get_config.return_value = _mock_config(api_key="")
        app = _make_app(rate_limit_max=10, rate_limit_window=60)
        client = TestClient(app)

        response = client.get("/test")
        assert response.status_code == 200
        assert "X-RateLimit-Remaining" in response.headers

    @patch("app.middleware.get_config")
    def test_rate_limit_exceeded_returns_429(self, mock_get_config):
        """After exhausting the bucket, subsequent requests get 429."""
        mock_get_config.return_value = _mock_config(api_key="")
        app = _make_app(rate_limit_max=3, rate_limit_window=60)
        client = TestClient(app, raise_server_exceptions=False)

        # Exhaust the bucket
        for _ in range(3):
            resp = client.get("/test")
            assert resp.status_code == 200

        # Next request should be rate-limited
        response = client.get("/test")
        assert response.status_code == 429
        assert "Rate limit exceeded" in response.json()["detail"]

    @patch("app.middleware.get_config")
    def test_health_path_skips_rate_limiting(self, mock_get_config):
        """Requests to /health should bypass rate limiting entirely."""
        mock_get_config.return_value = _mock_config(api_key="")
        app = _make_app(rate_limit_max=1, rate_limit_window=60)
        client = TestClient(app)

        # Even with max_requests=1, /health should always succeed
        for _ in range(5):
            response = client.get("/health")
            assert response.status_code == 200
        # /health responses should NOT have the rate-limit header
        assert "X-RateLimit-Remaining" not in response.headers

    @patch("app.middleware.get_config")
    def test_docs_path_skips_rate_limiting(self, mock_get_config):
        """Requests to /docs should bypass rate limiting."""
        mock_get_config.return_value = _mock_config(api_key="")
        app = _make_app(rate_limit_max=1, rate_limit_window=60)
        client = TestClient(app)

        for _ in range(5):
            response = client.get("/docs")
            assert response.status_code == 200

    @patch("app.middleware.get_config")
    def test_openapi_path_skips_rate_limiting(self, mock_get_config):
        """Requests to /openapi.json should bypass rate limiting."""
        mock_get_config.return_value = _mock_config(api_key="")
        app = _make_app(rate_limit_max=1, rate_limit_window=60)
        client = TestClient(app)

        for _ in range(5):
            response = client.get("/openapi.json")
            assert response.status_code == 200

    @patch("app.middleware.get_config")
    def test_rate_limit_per_ip(self, mock_get_config):
        """Different IPs should have independent rate-limit buckets."""
        mock_get_config.return_value = _mock_config(api_key="")
        app = _make_app(rate_limit_max=1, rate_limit_window=60)
        client = TestClient(app, raise_server_exceptions=False)

        # First IP uses its token
        resp1 = client.get("/test", headers={"X-Forwarded-For": "1.2.3.4"})
        assert resp1.status_code == 200

        # Same IP is now exhausted
        resp2 = client.get("/test", headers={"X-Forwarded-For": "1.2.3.4"})
        assert resp2.status_code == 429

        # Different IP should still work
        resp3 = client.get("/test", headers={"X-Forwarded-For": "5.6.7.8"})
        assert resp3.status_code == 200


# ------------------------------------------------------------------
# 10  TimingMiddleware
# ------------------------------------------------------------------


class TestTimingMiddleware:
    """Tests for the TimingMiddleware."""

    @patch("app.middleware.get_config")
    def test_adds_x_response_time_header(self, mock_get_config):
        """Every response should include an X-Response-Time header."""
        mock_get_config.return_value = _mock_config(api_key="")
        app = _make_app(include_rate_limit=False, include_timing=True)
        client = TestClient(app)

        response = client.get("/test")
        assert response.status_code == 200
        assert "X-Response-Time" in response.headers

        # Header should have the format "<number>ms"
        timing_value = response.headers["X-Response-Time"]
        assert timing_value.endswith("ms")
        numeric_part = timing_value.replace("ms", "")
        assert float(numeric_part) >= 0

    @patch("app.middleware.get_config")
    def test_timing_header_on_health_endpoint(self, mock_get_config):
        """Timing header should be present even on exempt endpoints."""
        mock_get_config.return_value = _mock_config(api_key="")
        app = _make_app(include_rate_limit=False, include_timing=True)
        client = TestClient(app)

        response = client.get("/health")
        assert response.status_code == 200
        assert "X-Response-Time" in response.headers
