# Architecture Documentation

## Pipeline Flow

This document describes the end-to-end flow of a query through FinRAGX.

### 1. Input Guardrails (`app/guardrails.py`)

Every query passes through validation before any computation:

- **Length check**: Rejects queries exceeding `GUARDRAILS_MAX_QUERY_LENGTH`
- **Prompt injection detection**: 10+ regex patterns for common injection vectors
- **PII scanning**: Detects emails, phone numbers, SSN, credit cards, Aadhaar, PAN

If any check fails, the query is rejected immediately with a descriptive reason.

### 2. Query Routing (`app/agents/router_agent.py`)

The router classifies the query into one of four intents:

| Intent | Action |
|--------|--------|
| `factual` | Standard RAG retrieval + answer |
| `comparison` | Multi-document retrieval (higher `max_docs`) |
| `summary` | Broader retrieval with summarization prompt |
| `out_of_scope` | Immediate rejection (no retrieval) |

Uses a **two-tier classifier**: fast regex rules first, LLM fallback for ambiguous queries.

### 3. Hybrid Retrieval (`app/hierarchical_retriever.py`)

Two parallel retrieval paths:

- **Dense retrieval**: Query → E5-large-v2 embedding → FAISS inner-product search → top-20
- **Sparse retrieval**: Query → BM25 tokenization → BM25Okapi scoring → top-20

Results are merged using **Reciprocal Rank Fusion (RRF)**:

```
RRF_score(d) = Σ 1/(k + rank_i(d))  for each result list i
```

RRF is robust because it doesn't depend on raw score magnitudes — only ranks.

### 4. Cross-Encoder Reranking (`app/reranker.py`)

The fused results (up to 40 chunks) are re-scored by a cross-encoder model
(`ms-marco-MiniLM-L-6-v2`) that sees the full (query, passage) pair jointly.

This is significantly more accurate than bi-encoder dot-product scoring but
too expensive to run on the full corpus — hence we use it as a second stage.

Output: top-5 chunks, re-scored and re-sorted.

### 5. Multi-Agent Orchestration (`app/agents/orchestrator.py`)

The answer generation uses a **self-correcting loop**:

1. **Answer Agent** generates a grounded response from the retrieved context
2. **Critic Agent** validates that every claim in the answer is supported by context
3. If the critic rejects, the issues are fed back to the answer agent for correction
4. Loop repeats up to `max_iters` times (default: 2)

This implements the **Corrective RAG** pattern — the system self-heals rather
than returning potentially hallucinated answers.

### 6. Provenance Tracking (`app/provenance.py`)

After answer validation:

- Each retrieved chunk becomes a numbered citation `[1]`, `[2]`, etc.
- The most relevant sentence from each chunk is extracted as a supporting excerpt
- Citations are appended to the answer text
- Full provenance trace is included in the API response

### 7. Confidence Calibration (`app/rag.py`)

Confidence is not just the average retrieval score. It's a weighted combination of:

- **Top rerank score** (50% weight) — primary signal
- **Average rerank score** (30% weight) — corpus-level relevance
- **Score spread** (20% weight) — narrow spread = focused, high-confidence retrieval

Capped at [0.05, 0.95] to avoid overconfidence.

## LLM Backend (`app/llm.py`)

Uses a **local-first, cloud-fallback** pattern:

1. Try Ollama (local) with exponential backoff
2. If all local retries fail, switch to Groq (cloud)
3. If both fail, raise RuntimeError with both error traces

This provides cost efficiency (local is free) with high availability (cloud fallback).

---

## v2 Enhancements

### Semantic Cache (`app/semantic_cache.py`)

Uses FAISS `IndexFlatIP` to detect semantically similar queries before hitting the LLM:

- **Threshold**: Cosine similarity ≥ 0.92 → cache hit
- **TTL**: Entries expire after 1 hour (configurable)
- **Eviction**: LRU when max entries exceeded
- **Thread-safe**: All operations protected by lock

Impact: 40-60% reduction in LLM API calls for production workloads with repeated query patterns.

### Query Decomposition (`app/agents/query_decomposer.py`)

Breaks complex multi-hop queries into simpler sub-queries:

- **Rule-based**: Regex patterns for comparison, multi-topic, and list queries (zero cost)
- **LLM fallback**: For complex cases that rules don't cover
- **Synthesis**: Combines sub-query results with generated synthesis instructions

### Pipeline Tracing (`app/tracing.py`)

Span-based tracing for every pipeline stage:

- Timing, attributes, and error tracking per span
- Bottleneck detection (identifies slowest stage)
- Structured JSON logging for analysis

### API Security (`app/middleware.py`)

Production middleware stack:

- **API Key auth**: Optional `X-API-Key` header (disabled when key is empty)
- **Rate limiting**: Per-IP token bucket with configurable limits
- **Timing headers**: `X-Response-Time` on every response

### SSE Streaming (`POST /ask/stream`)

Server-Sent Events endpoint for progressive response delivery:

- Emits `stage` events as each pipeline stage completes
- Final `result` event with the complete response
- Reduces perceived latency significantly

### Document Ingestion API (`POST /ingest`)

File upload endpoint for on-the-fly document ingestion:

- Supports PDF, DOCX, TXT
- Page-level PDF text extraction and chunk metadata tracking
- Hash-based deduplication via `IngestManager`
- Hot-reloads the retriever so new docs are searchable immediately

### NLI Faithfulness Evaluation (`eval/nli_faithfulness.py`)

Claim-level entailment checking alongside retrieval and guardrail metrics (`eval/eval_runner.py`):

- Extracts answer claims (excluding trailing provenance citation blocks)
- Verifies claims against retrieved context passages using `cross-encoder/nli-deberta-v3-base` with softmax probabilities and bounded-length premise windows
- Tracks `precision_at_k`, `source_recall`, `keyword_faithfulness`, `injection_detection_rate`, and `ood_detection_rate`
