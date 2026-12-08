"""
Middleware stack for production-grade API security and observability.

Includes:
- API Key authentication (optional, configurable)
- Token bucket rate limiting (per-IP)
- Request/response timing headers
- Structured request logging
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, Request, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from app.config import get_config

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# API Key Authentication
# ------------------------------------------------------------------

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Security(_api_key_header)) -> str | None:
    """
    Verify the API key if authentication is enabled.

    If FINRAGX_API_KEY is not set, authentication is disabled (open access).
    This allows easy local development while supporting production auth.
    """
    cfg = get_config()
    expected_key = cfg.api_key

    if not expected_key:
        return None  # Auth disabled

    if not api_key:
        raise HTTPException(status_code=401, detail="Missing API key")

    if api_key != expected_key:
        raise HTTPException(status_code=403, detail="Invalid API key")

    return api_key


# ------------------------------------------------------------------
# Rate Limiter (Token Bucket)
# ------------------------------------------------------------------


@dataclass
class TokenBucket:
    """Token bucket rate limiter state for a single client."""

    tokens: float
    last_refill: float
    max_tokens: float
    refill_rate: float  # tokens per second

    def consume(self) -> bool:
        """Try to consume one token. Returns True if allowed."""
        now = time.time()
        elapsed = now - self.last_refill
        self.tokens = min(self.max_tokens, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Per-IP token bucket rate limiter.

    Limits clients to `max_requests` requests per `window_seconds`.
    Returns 429 Too Many Requests when exceeded.
    """

    def __init__(
        self,
        app,
        max_requests: int = 30,
        window_seconds: int = 60,
    ):
        super().__init__(app)
        self.max_requests = max_requests
        self.refill_rate = max_requests / window_seconds
        self.buckets: dict[str, TokenBucket] = {}

    def _get_client_id(self, request: Request) -> str:
        """Get a unique identifier for the client."""
        forwarded = request.headers.get("X-Forwarded-For")
        ip = forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "unknown")
        return hashlib.md5(ip.encode()).hexdigest()[:12]

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        # Skip rate limiting for health checks
        if request.url.path in ("/health", "/docs", "/openapi.json"):
            return await call_next(request)

        client_id = self._get_client_id(request)

        if client_id not in self.buckets:
            self.buckets[client_id] = TokenBucket(
                tokens=float(self.max_requests),
                last_refill=time.time(),
                max_tokens=float(self.max_requests),
                refill_rate=self.refill_rate,
            )

        bucket = self.buckets[client_id]

        if not bucket.consume():
            logger.warning("Rate limit exceeded for client %s", client_id)
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please try again later."},
                headers={"Retry-After": str(int(1 / self.refill_rate))},
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Remaining"] = str(int(bucket.tokens))
        return response


# ------------------------------------------------------------------
# Request Timing Middleware
# ------------------------------------------------------------------


class TimingMiddleware(BaseHTTPMiddleware):
    """Add X-Response-Time header to every response."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Response-Time"] = f"{elapsed_ms:.1f}ms"
        return response
