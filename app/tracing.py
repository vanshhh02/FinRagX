"""
OpenTelemetry-style tracing for the RAG pipeline.

Provides lightweight span-based tracing without requiring a full OTel
collector. Each pipeline stage emits structured spans that can be:
- Logged as JSON (default)
- Exported to Jaeger/Zipkin (if configured)
- Used for latency analysis and bottleneck detection

Stages traced:
  guardrails → router → retrieval_dense → retrieval_bm25 → rrf_fusion →
  rerank → cache_check → llm_answer → llm_critic → provenance → total
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator

logger = logging.getLogger(__name__)


@dataclass
class Span:
    """A single trace span representing one pipeline stage."""

    name: str
    trace_id: str
    start_time: float = 0.0
    end_time: float = 0.0
    duration_ms: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            "attributes": self.attributes,
            "error": self.error,
        }


@dataclass
class PipelineTrace:
    """
    Complete trace of a single RAG pipeline execution.

    Collects spans from all stages and provides summary statistics.
    """

    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    query: str = ""
    spans: list[Span] = field(default_factory=list)
    start_time: float = 0.0
    end_time: float = 0.0

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Generator[Span, None, None]:
        """
        Context manager for timing a pipeline stage.

        Usage:
            with trace.span("retrieval", top_k=20) as s:
                results = retriever.search(query)
                s.attributes["num_results"] = len(results)
        """
        s = Span(name=name, trace_id=self.trace_id, attributes=attributes)
        s.start_time = time.perf_counter()

        try:
            yield s
            s.status = "ok"
        except Exception as e:
            s.status = "error"
            s.error = str(e)[:200]
            raise
        finally:
            s.end_time = time.perf_counter()
            s.duration_ms = (s.end_time - s.start_time) * 1000
            self.spans.append(s)

    @property
    def total_duration_ms(self) -> float:
        if self.end_time and self.start_time:
            return (self.end_time - self.start_time) * 1000
        return sum(s.duration_ms for s in self.spans)

    def summary(self) -> dict[str, Any]:
        """Generate a summary of the trace for logging/debugging."""
        span_breakdown = {}
        for s in self.spans:
            span_breakdown[s.name] = {
                "duration_ms": round(s.duration_ms, 2),
                "status": s.status,
                **{k: v for k, v in s.attributes.items() if not isinstance(v, (list, dict))},
            }

        total = self.total_duration_ms
        return {
            "trace_id": self.trace_id,
            "query": self.query[:100],
            "total_duration_ms": round(total, 2),
            "num_spans": len(self.spans),
            "stages": span_breakdown,
            "bottleneck": max(self.spans, key=lambda s: s.duration_ms).name if self.spans else None,
            "bottleneck_pct": round(
                (max(s.duration_ms for s in self.spans) / total * 100) if total > 0 and self.spans else 0,
                1,
            ),
        }

    def log_trace(self) -> None:
        """Log the full trace summary as structured JSON."""
        summary = self.summary()
        logger.info(
            "Pipeline trace complete",
            extra={"trace": summary},
        )

        # Log individual spans for detailed analysis
        for s in self.spans:
            level = logging.WARNING if s.status == "error" else logging.DEBUG
            logger.log(
                level,
                "  [%s] %s: %.1fms %s",
                s.trace_id[:8],
                s.name,
                s.duration_ms,
                f"ERROR: {s.error}" if s.error else "",
            )
