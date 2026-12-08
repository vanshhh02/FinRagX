"""
Tests for the tracing module.
"""

import logging
import time

import pytest

from app.tracing import PipelineTrace, Span


class TestSpan:
    def test_span_defaults(self):
        s = Span(name="test_stage", trace_id="abc123")
        assert s.name == "test_stage"
        assert s.trace_id == "abc123"
        assert s.start_time == 0.0
        assert s.end_time == 0.0
        assert s.duration_ms == 0.0
        assert s.attributes == {}
        assert s.status == "ok"
        assert s.error is None

    def test_to_dict_basic(self):
        s = Span(name="retrieval", trace_id="abc123", duration_ms=42.567, status="ok")
        d = s.to_dict()
        assert d["name"] == "retrieval"
        assert d["trace_id"] == "abc123"
        assert d["duration_ms"] == 42.57  # rounded to 2 decimals
        assert d["status"] == "ok"
        assert d["attributes"] == {}
        assert d["error"] is None

    def test_to_dict_with_error(self):
        s = Span(name="llm", trace_id="x", status="error", error="timeout")
        d = s.to_dict()
        assert d["status"] == "error"
        assert d["error"] == "timeout"

    def test_to_dict_with_attributes(self):
        s = Span(name="rerank", trace_id="x", attributes={"top_k": 10, "model": "bge"})
        d = s.to_dict()
        assert d["attributes"]["top_k"] == 10
        assert d["attributes"]["model"] == "bge"


class TestPipelineTrace:
    def test_trace_id_auto_generated(self):
        trace = PipelineTrace()
        assert len(trace.trace_id) == 16
        assert isinstance(trace.trace_id, str)

    def test_trace_id_unique(self):
        ids = {PipelineTrace().trace_id for _ in range(50)}
        assert len(ids) == 50

    def test_default_fields(self):
        trace = PipelineTrace()
        assert trace.query == ""
        assert trace.spans == []
        assert trace.start_time == 0.0
        assert trace.end_time == 0.0


class TestSpanContextManager:
    def test_span_adds_to_trace(self):
        trace = PipelineTrace(query="test query")
        with trace.span("retrieval"):
            pass
        assert len(trace.spans) == 1
        assert trace.spans[0].name == "retrieval"

    def test_span_timing_recorded(self):
        trace = PipelineTrace()
        with trace.span("slow_stage"):
            time.sleep(0.02)  # 20ms
        s = trace.spans[0]
        assert s.start_time > 0
        assert s.end_time > s.start_time
        assert s.duration_ms >= 15  # allow some tolerance

    def test_span_status_ok_on_success(self):
        trace = PipelineTrace()
        with trace.span("ok_stage"):
            _ = 1 + 1
        assert trace.spans[0].status == "ok"

    def test_span_records_error(self):
        trace = PipelineTrace()
        with pytest.raises(ValueError, match="boom"):
            with trace.span("failing_stage"):
                raise ValueError("boom")
        assert len(trace.spans) == 1
        s = trace.spans[0]
        assert s.status == "error"
        assert s.error == "boom"

    def test_span_error_truncated_to_200_chars(self):
        trace = PipelineTrace()
        long_msg = "x" * 300
        with pytest.raises(RuntimeError):
            with trace.span("err"):
                raise RuntimeError(long_msg)
        assert len(trace.spans[0].error) == 200

    def test_span_reraises_exception(self):
        trace = PipelineTrace()
        with pytest.raises(TypeError):
            with trace.span("bad"):
                raise TypeError("type err")

    def test_span_still_recorded_on_error(self):
        """Span must be appended even when exception occurs."""
        trace = PipelineTrace()
        with pytest.raises(RuntimeError):
            with trace.span("will_fail"):
                raise RuntimeError("fail")
        assert len(trace.spans) == 1
        assert trace.spans[0].duration_ms >= 0

    def test_span_attributes_from_kwargs(self):
        trace = PipelineTrace()
        with trace.span("retrieval", top_k=20, method="dense") as s:
            pass
        assert s.attributes["top_k"] == 20
        assert s.attributes["method"] == "dense"

    def test_span_attributes_modified_inside(self):
        trace = PipelineTrace()
        with trace.span("retrieval") as s:
            s.attributes["num_results"] = 42
        assert trace.spans[0].attributes["num_results"] == 42

    def test_nested_spans(self):
        trace = PipelineTrace(query="nested test")
        with trace.span("outer"):
            with trace.span("inner"):
                time.sleep(0.01)
        assert len(trace.spans) == 2
        inner, outer = trace.spans[0], trace.spans[1]
        assert inner.name == "inner"
        assert outer.name == "outer"
        # Outer should be longer than or equal to inner
        assert outer.duration_ms >= inner.duration_ms

    def test_multiple_sequential_spans(self):
        trace = PipelineTrace()
        stages = ["guardrails", "router", "retrieval", "rerank", "llm"]
        for stage in stages:
            with trace.span(stage):
                pass
        assert len(trace.spans) == 5
        assert [s.name for s in trace.spans] == stages

    def test_span_inherits_trace_id(self):
        trace = PipelineTrace(trace_id="fixed_trace_id_1")
        with trace.span("stage_a") as s:
            pass
        assert s.trace_id == "fixed_trace_id_1"


class TestTotalDuration:
    def test_total_duration_from_start_end(self):
        trace = PipelineTrace()
        trace.start_time = 100.0
        trace.end_time = 100.5
        assert trace.total_duration_ms == pytest.approx(500.0)

    def test_total_duration_sum_of_spans(self):
        trace = PipelineTrace()
        with trace.span("a"):
            time.sleep(0.01)
        with trace.span("b"):
            time.sleep(0.01)
        total = trace.total_duration_ms
        assert total >= 15  # at least ~20ms combined, allow tolerance

    def test_total_duration_prefers_start_end(self):
        """When start_time and end_time are set, spans sum is ignored."""
        trace = PipelineTrace()
        trace.start_time = 1.0
        trace.end_time = 2.0
        with trace.span("ignored_for_total"):
            pass
        assert trace.total_duration_ms == pytest.approx(1000.0)


class TestSummary:
    def _build_trace_with_spans(self):
        """Helper to build a trace with known spans."""
        trace = PipelineTrace(trace_id="summary_trace", query="What is GDPR?")
        # Manually create spans with controlled durations
        s1 = Span(name="retrieval", trace_id=trace.trace_id, duration_ms=100.0, status="ok")
        s2 = Span(name="rerank", trace_id=trace.trace_id, duration_ms=50.0, status="ok",
                   attributes={"top_k": 5})
        s3 = Span(name="llm", trace_id=trace.trace_id, duration_ms=200.0, status="ok")
        trace.spans = [s1, s2, s3]
        return trace

    def test_summary_keys(self):
        trace = self._build_trace_with_spans()
        summary = trace.summary()
        expected_keys = {"trace_id", "query", "total_duration_ms", "num_spans",
                         "stages", "bottleneck", "bottleneck_pct"}
        assert set(summary.keys()) == expected_keys

    def test_summary_trace_id(self):
        trace = self._build_trace_with_spans()
        assert trace.summary()["trace_id"] == "summary_trace"

    def test_summary_query_truncated(self):
        trace = PipelineTrace(query="Q" * 200)
        s = Span(name="stage", trace_id=trace.trace_id, duration_ms=10.0)
        trace.spans = [s]
        summary = trace.summary()
        assert len(summary["query"]) == 100

    def test_summary_num_spans(self):
        trace = self._build_trace_with_spans()
        assert trace.summary()["num_spans"] == 3

    def test_summary_total_duration(self):
        trace = self._build_trace_with_spans()
        # Sum of 100 + 50 + 200 = 350
        assert trace.summary()["total_duration_ms"] == 350.0

    def test_summary_stages_breakdown(self):
        trace = self._build_trace_with_spans()
        stages = trace.summary()["stages"]
        assert "retrieval" in stages
        assert "rerank" in stages
        assert "llm" in stages
        assert stages["retrieval"]["duration_ms"] == 100.0
        assert stages["rerank"]["duration_ms"] == 50.0
        assert stages["llm"]["duration_ms"] == 200.0

    def test_summary_stage_includes_scalar_attributes(self):
        trace = self._build_trace_with_spans()
        stages = trace.summary()["stages"]
        assert stages["rerank"]["top_k"] == 5

    def test_summary_stage_excludes_complex_attributes(self):
        """Lists and dicts in attributes should not appear in the summary."""
        trace = PipelineTrace(trace_id="t")
        s = Span(name="stage", trace_id="t", duration_ms=10.0,
                 attributes={"items": [1, 2, 3], "meta": {"k": "v"}, "count": 7})
        trace.spans = [s]
        stage = trace.summary()["stages"]["stage"]
        assert "count" in stage
        assert "items" not in stage
        assert "meta" not in stage

    def test_summary_bottleneck_detection(self):
        trace = self._build_trace_with_spans()
        summary = trace.summary()
        # llm has the longest duration (200ms)
        assert summary["bottleneck"] == "llm"

    def test_summary_bottleneck_pct(self):
        trace = self._build_trace_with_spans()
        summary = trace.summary()
        # 200 / 350 * 100 ≈ 57.1%
        assert summary["bottleneck_pct"] == pytest.approx(57.1, abs=0.1)

    def test_summary_no_spans(self):
        trace = PipelineTrace()
        summary = trace.summary()
        assert summary["bottleneck"] is None
        assert summary["bottleneck_pct"] == 0
        assert summary["num_spans"] == 0

    def test_summary_single_span_is_bottleneck(self):
        trace = PipelineTrace()
        s = Span(name="only", trace_id=trace.trace_id, duration_ms=99.0)
        trace.spans = [s]
        summary = trace.summary()
        assert summary["bottleneck"] == "only"
        assert summary["bottleneck_pct"] == 100.0


class TestLogTrace:
    def test_log_trace_runs_without_error(self):
        trace = PipelineTrace(query="log test")
        with trace.span("stage_a"):
            pass
        # Should not raise
        trace.log_trace()

    def test_log_trace_empty_spans(self):
        trace = PipelineTrace()
        # Should not raise even with no spans
        trace.log_trace()

    def test_log_trace_calls_logger_info(self, caplog):
        trace = PipelineTrace(query="logged query")
        with trace.span("retrieval"):
            pass
        with caplog.at_level(logging.INFO, logger="app.tracing"):
            trace.log_trace()
        assert "Pipeline trace complete" in caplog.text

    def test_log_trace_warns_on_error_span(self, caplog):
        trace = PipelineTrace()
        with pytest.raises(ValueError):
            with trace.span("bad_stage"):
                raise ValueError("oops")
        with caplog.at_level(logging.WARNING, logger="app.tracing"):
            trace.log_trace()
        assert "ERROR: oops" in caplog.text

    def test_log_trace_debug_for_ok_spans(self, caplog):
        trace = PipelineTrace()
        with trace.span("ok_stage"):
            pass
        with caplog.at_level(logging.DEBUG, logger="app.tracing"):
            trace.log_trace()
        assert "ok_stage" in caplog.text
