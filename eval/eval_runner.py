"""
FinRAGX Evaluation Runner.

Runs the RAG pipeline against a gold-standard test suite and computes:
- Retrieval metrics: Precision@K, source recall
- Answer metrics: keyword faithfulness, NLI-based faithfulness, rejection/acceptance accuracy
- Performance metrics: latency P50/P95/P99
- Guardrail metrics: injection and out-of-scope (OOD) detection rates

Usage:
    python -m eval.eval_runner
    python -m eval.eval_runner --output eval/results.json
    python -m eval.eval_runner --nli   # Enable NLI-based faithfulness
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any

# Fix import path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from app.rag import RAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger(__name__)


def _safe_rate(hits: int, total: int) -> float | None:
    """Compute a rounded accuracy/rate metric or None when no cases apply."""
    return round(hits / total, 3) if total > 0 else None


def _percentile(values: list[float], pct: float) -> float:
    """Compute latency percentile without out-of-range indexing."""
    if not values:
        return 0.0
    if len(values) == 1:
        return round(values[0], 1)
    ordered = sorted(values)
    idx = min(int(len(ordered) * pct), len(ordered) - 1)
    return round(ordered[idx], 1)


def _compute_precision_at_k(
    result: dict[str, Any],
    expected_docs: set[str],
    top_k: int,
) -> float:
    """Compute document-level Precision@K over the top-K retrieved citations."""
    citations = result.get("citations") or []
    if citations:
        ranked_items = citations[:top_k]
    else:
        ranked_items = [{"document": doc} for doc in (result.get("sources") or [])[:top_k]]

    if not ranked_items:
        return 0.0

    relevant = sum(1 for item in ranked_items if item.get("document") in expected_docs)
    return round(relevant / len(ranked_items), 3)


def _extract_nli_context(result: dict[str, Any]) -> list[str] | str:
    """Extract retrieved context passages for NLI verification."""
    contexts = result.get("_contexts")
    if isinstance(contexts, list) and any(isinstance(c, str) and c.strip() for c in contexts):
        return [c for c in contexts if isinstance(c, str) and c.strip()]

    excerpts = [
        c["excerpt"].strip()
        for c in (result.get("citations") or [])
        if isinstance(c, dict) and isinstance(c.get("excerpt"), str) and c["excerpt"].strip()
    ]
    if excerpts:
        return excerpts

    return ""


def run_eval(
    test_file: str = "eval/gold_queries.json",
    output_file: str | None = None,
    use_nli: bool = False,
    top_k: int = 5,
) -> dict:
    """
    Run full evaluation suite.

    Args:
        test_file: Path to gold-standard test cases JSON.
        output_file: Optional path to write results JSON.
        use_nli: If True, use NLI-based faithfulness (DeBERTa) in addition
                 to keyword-based checking.
        top_k: Cutoff K used for pipeline retrieval and Precision@K.

    Returns a dict of computed metrics and per-test results.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    logger.info("=" * 60)
    logger.info("FinRAGX EVALUATION RUNNER")
    logger.info("=" * 60)

    with open(test_file, "r") as f:
        tests = json.load(f)

    logger.info("Loaded %d test cases from %s", len(tests), test_file)

    nli_evaluator = None
    if use_nli:
        from eval.nli_faithfulness import verify_faithfulness

        nli_evaluator = verify_faithfulness
        logger.info("NLI-based faithfulness evaluation ENABLED")

    rag = RAGPipeline(top_k=top_k)

    results = []
    latencies: list[float] = []
    correct_rejections = 0
    correct_acceptances = 0
    keyword_hits = 0
    source_recall_hits = 0
    precision_scores: list[float] = []

    total_rejection_tests = 0
    total_acceptance_tests = 0
    total_keyword_tests = 0
    total_source_tests = 0

    category_reject_totals: dict[str, int] = {"injection": 0, "out_of_scope": 0}
    category_reject_hits: dict[str, int] = {"injection": 0, "out_of_scope": 0}
    nli_scores: list[float] = []

    for i, test in enumerate(tests, 1):
        test_id = test["id"]
        query = test["query"]
        should_reject = test.get("should_reject", False)
        expected_docs = set(test.get("expected_docs", []))
        must_contain = test.get("must_contain", [])
        category = test.get("category", "unknown")

        logger.info("\n[%d/%d] %s (%s)", i, len(tests), test_id, category)
        logger.info("  Query: %s", query)

        start = time.perf_counter()
        result = rag.run(query)
        latency_ms = (time.perf_counter() - start) * 1000
        latencies.append(latency_ms)

        was_rejected = result.get("rejected", False)
        answer = result.get("answer", "") or ""
        sources = set(result.get("sources", []))
        confidence = result.get("confidence", 0.0)

        logger.info(
            "  Rejected: %s | Confidence: %.3f | Latency: %.0fms",
            was_rejected,
            confidence,
            latency_ms,
        )

        # --- Metric: Rejection / Acceptance & Guardrail Breakdown ---
        if should_reject:
            total_rejection_tests += 1
            if category in category_reject_totals:
                category_reject_totals[category] += 1
            if was_rejected:
                correct_rejections += 1
                if category in category_reject_hits:
                    category_reject_hits[category] += 1
                logger.info("  ✅ Correctly rejected")
            else:
                logger.info("  ❌ Should have been rejected")
        else:
            total_acceptance_tests += 1
            if not was_rejected:
                correct_acceptances += 1
                logger.info("  ✅ Correctly accepted")
            else:
                logger.info("  ❌ Incorrectly rejected: %s", result.get("reason"))

        # --- Metric: Keyword Faithfulness ---
        keyword_passed: bool | None = None
        if must_contain and not was_rejected:
            total_keyword_tests += 1
            answer_lower = answer.lower()
            keyword_passed = all(kw.lower() in answer_lower for kw in must_contain)
            if keyword_passed:
                keyword_hits += 1
                logger.info("  ✅ All keywords found")
            else:
                missing = [kw for kw in must_contain if kw.lower() not in answer_lower]
                logger.info("  ❌ Missing keywords: %s", missing)

        # --- Metric: Retrieval (Precision@K & Source Recall) ---
        source_recall_passed: bool | None = None
        precision_k: float | None = None
        if expected_docs and not was_rejected:
            total_source_tests += 1
            precision_k = _compute_precision_at_k(result, expected_docs, top_k=top_k)
            precision_scores.append(precision_k)

            source_recall_passed = expected_docs.issubset(sources)
            if source_recall_passed:
                source_recall_hits += 1
                logger.info("  ✅ Source recall: all expected docs found (P@%d=%.3f)", top_k, precision_k)
            else:
                missing_docs = expected_docs - sources
                logger.info("  ❌ Missing source docs: %s (P@%d=%.3f)", missing_docs, top_k, precision_k)

        # --- Metric: NLI-based Faithfulness ---
        nli_result_data = None
        if nli_evaluator and answer and not was_rejected:
            context = _extract_nli_context(result)
            if not context:
                logger.warning("  No retrieved context/excerpts found for %s; NLI will mark claims neutral", test_id)
            nli_result = nli_evaluator(answer, context)
            nli_scores.append(nli_result.faithfulness_score)
            nli_result_data = nli_result.to_dict()
            logger.info(
                "  NLI faithfulness: %.2f (%d/%d claims supported)",
                nli_result.faithfulness_score,
                nli_result.num_supported,
                nli_result.num_claims,
            )

        test_result: dict[str, Any] = {
            "id": test_id,
            "category": category,
            "query": query,
            "rejected": was_rejected,
            "should_reject": should_reject,
            "answer_preview": answer[:200] if answer else None,
            "confidence": confidence,
            "sources": list(sources),
            "latency_ms": round(latency_ms, 1),
        }
        if keyword_passed is not None:
            test_result["keyword_passed"] = keyword_passed
        if source_recall_passed is not None:
            test_result["source_recall_passed"] = source_recall_passed
        if precision_k is not None:
            test_result["precision_at_k"] = precision_k
        if nli_result_data:
            test_result["nli_faithfulness"] = nli_result_data
        results.append(test_result)

    # ------------------------------------------------------------------
    # Compute aggregate metrics
    # ------------------------------------------------------------------
    metrics: dict[str, Any] = {
        "total_tests": len(tests),
        "rejection_accuracy": _safe_rate(correct_rejections, total_rejection_tests),
        "acceptance_accuracy": _safe_rate(correct_acceptances, total_acceptance_tests),
        "injection_detection_rate": _safe_rate(
            category_reject_hits["injection"], category_reject_totals["injection"]
        ),
        "ood_detection_rate": _safe_rate(
            category_reject_hits["out_of_scope"], category_reject_totals["out_of_scope"]
        ),
        "keyword_faithfulness": _safe_rate(keyword_hits, total_keyword_tests),
        "precision_at_k": (
            round(sum(precision_scores) / len(precision_scores), 3)
            if precision_scores else None
        ),
        "source_recall": _safe_rate(source_recall_hits, total_source_tests),
        "latency_p50_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "latency_p95_ms": _percentile(latencies, 0.95),
        "latency_p99_ms": _percentile(latencies, 0.99),
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
    }

    if use_nli:
        metrics["nli_faithfulness_avg"] = (
            round(statistics.mean(nli_scores), 4) if nli_scores else None
        )
        metrics["nli_faithfulness_min"] = (
            round(min(nli_scores), 4) if nli_scores else None
        )
        metrics["nli_evaluated_count"] = len(nli_scores)

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 60)
    for k, v in metrics.items():
        logger.info("  %-25s %s", k, v if v is not None else "N/A")
    logger.info("=" * 60)

    output = {"metrics": metrics, "results": results}
    if output_file:
        out_path = Path(output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
        logger.info("Results saved to %s", output_file)

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FinRAGX Evaluation Runner")
    parser.add_argument(
        "--tests", default="eval/gold_queries.json", help="Test suite JSON"
    )
    parser.add_argument(
        "--output", default="eval/results.json", help="Output results file"
    )
    parser.add_argument(
        "--nli",
        action="store_true",
        default=False,
        help="Enable NLI-based faithfulness evaluation (DeBERTa)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Top-K cutoff for pipeline retrieval and Precision@K",
    )
    args = parser.parse_args()

    run_eval(args.tests, args.output, use_nli=args.nli, top_k=args.top_k)
