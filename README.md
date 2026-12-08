# FinRAGX

Hybrid Retrieval-Augmented Generation system for financial and compliance document analysis, built with dense/sparse retrieval, cross-encoder reranking, multi-agent answer validation, page-level provenance, and automated evaluation.

[![CI](https://github.com/vanshhh02/FinRAGX/actions/workflows/ci.yml/badge.svg)](https://github.com/vanshhh02/FinRAGX/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Key Capabilities

- **Hybrid Retrieval + Reranking**: Combines E5-large-v2 dense vector search (FAISS) with BM25 lexical matching via Reciprocal Rank Fusion (RRF), followed by `ms-marco-MiniLM-L-6-v2` cross-encoder reranking.
- **Corrective Answer Validation**: Runs an Answer → Critic LLM verification loop (up to 2 iterations) against retrieved passages before emitting a response.
- **Query Routing & Multi-Hop Decomposition**: Rule-first classifiers with LLM fallback route queries (`factual`, `comparison`, `summary`, `out_of_scope`) and split comparison/multi-topic questions into sub-queries.
- **Guardrails & API Controls**: Input validation (length bounds, prompt-injection patterns, PII scanning), context token budgeting, optional `X-API-Key` authentication, per-IP token-bucket rate limiting, and latency headers.
- **Page-Level Provenance**: PDF ingestion preserves 1-indexed page numbers through semantic chunking so citations link back to source files, chunk IDs, excerpts, and page numbers.
- **Incremental Ingestion & Evaluation**: SHA-256 manifest tracking skips unchanged files across CLI and `POST /ingest`; evaluation harness measures retrieval precision/recall, guardrail rates, latency percentiles, and NLI entailment.

---

## Architecture

### Request Execution Flow

```text
User Query
   │
   ▼
Guardrails (app/guardrails.py) ──[invalid / injection / PII]──► Reject
   │
   ▼
Semantic Cache (app/semantic_cache.py) ──[cosine ≥ 0.92 & TTL valid]──► Cached Response
   │
   ▼
Query Router (app/agents/router_agent.py) ──[out_of_scope]──► Reject
   │
   ▼
Query Decomposer (app/agents/query_decomposer.py)
   │  (rule-based fast path + LLM fallback → 1..N sub-queries)
   ▼
Hybrid Retriever (app/hierarchical_retriever.py)
   ├─► Dense: E5-large-v2 ("query:" prefix) → FAISS IndexFlatIP (top-20)
   └─► Sparse: BM25Okapi tokenization (top-20)
         │
         ▼
   RRF Fusion (k=60) ──► Cross-Encoder Rerank ──► Per-Doc Grouping
   │
   ▼
Context Token Budget Truncation (max 6000 tokens)
   │
   ▼
Orchestrator (app/agents/orchestrator.py)
   │  Retrieval quality pre-check → Answer Agent ◄──► Critic Agent (max 2 iters)
   ▼
Provenance & Confidence Calibration (app/provenance.py, app/rag.py)
   │  Numbered citations + page numbers + confidence score
   ▼
Cache Store & Pipeline Trace Summary (app/tracing.py)
```

### Design Decisions & Tradeoffs

| Component | Choice | Rationale | Tradeoff / Constraint |
|---|---|---|---|
| **Retrieval** | FAISS dense (`intfloat/e5-large-v2`) + BM25 (`rank_bm25`) merged via RRF | Captures semantic similarity while preserving exact match on citations like `"Article 32"` or `"ISO 27001"`. | In-memory `IndexFlatIP` targets `<100K` chunks on a single node; lacks server-side metadata filtering and HNSW indexing. |
| **Embeddings** | Asymmetric E5 prefixes (`passage:` vs `query:`) | Required by E5 instruction training to align document and query embedding spaces. | Changing embedding models requires rebuilding `faiss.index`. |
| **Reranking** | Cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) | Joint `(query, passage)` attention resolves bi-encoder ranking ambiguities on the top fused candidates. | Adds CPU latency per query; raw cross-encoder logits feed directly into confidence calibration. |
| **Generation & Critique** | Answer → Critic loop via Ollama → Groq fallback | Separates drafting from grounding verification; tries local Ollama first for privacy/cost before failing over to Groq. | Requires 2+ LLM calls per uncached query (up to 4 when retried), increasing tail latency. |
| **Semantic Cache** | Thread-safe in-memory FAISS cache (`0.92` threshold, 1h TTL, 500 LRU) | Eliminates redundant retrieval and LLM passes on repeated or paraphrased queries. | Process-local only; cache state is not shared across multiple API workers. |
| **Chunking** | `spaCy` (`en_core_web_sm`) sentences + `MiniLM` tokenizer (`300` tokens, `2`-sentence overlap) | Keeps sentence boundaries intact within page boundaries when PDF page metadata is present. | Adds model-load overhead (`spaCy` + tokenizer) at startup and during testing. |

---

## Quick Start

### Prerequisites

- Python 3.11+ (CI targets 3.11; tested up to 3.13)
- A running [Ollama](https://ollama.ai) instance (default `llama3:8b`) or a Groq API key (`LLM_GROQ_API_KEY`)

### 1. Clone & Install

```bash
git clone https://github.com/vanshhh02/FinRAGX.git
cd FinRAGX

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Configure Environment

```bash
cp .env.example .env
# Set LLM_GROQ_API_KEY (if using Groq fallback) and optionally FINRAGX_API_KEY
```

### 3. Ingest Documents

Place `.pdf`, `.docx`, or `.txt` files in `./data/` and build the FAISS and BM25 indexes:

```bash
# Full directory ingestion (skips unchanged files recorded in ingest_manifest.json)
python -m scripts.ingest --dir ./data/ --output data

# Incremental single-file ingestion into existing indexes
python -m scripts.ingest_single --file ./data/new_report.pdf --index-dir data
```

### 4. Run Services

```bash
# Start FastAPI backend (http://localhost:8000, Swagger UI at /docs)
uvicorn app.api:app --host 0.0.0.0 --port 8000

# Start Streamlit UI in a separate terminal (http://localhost:8501)
streamlit run ui/streamlit_app.py
```

### Docker Compose

`docker-compose.yml` starts the `api`, `ui`, and `ollama` containers on a shared bridge network with `./data` mounted to `/app/data`:

```bash
cp .env.example .env
docker-compose up --build
```

If using the local `ollama` container rather than Groq fallback, pull the configured model once Ollama is running:

```bash
docker exec -it finragx-ollama ollama pull llama3:8b
```

---

## API Reference

All `/ask`, `/ask/stream`, and `/ingest` routes pass through `TimingMiddleware` (`X-Response-Time`) and `RateLimitMiddleware` (`X-RateLimit-Remaining`, `429` + `Retry-After` when exceeded). `/health`, `/docs`, and `/openapi.json` bypass rate limiting.

When `FINRAGX_API_KEY` is non-empty, protected endpoints require `X-API-Key: <key>` (returns `401` if missing, `403` if invalid). Leave `FINRAGX_API_KEY` empty to disable auth during local development.

### `POST /ask`

Run the synchronous RAG pipeline.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-key-if-enabled" \
  -d '{"query": "What does GDPR say about encryption?"}'
```

```json
{
  "rejected": false,
  "answer": "According to Article 32 of GDPR, controllers and processors must implement encryption of personal data...\n\nSources:\n[1] gdpr.pdf — \"Article 32 requires the implementation of appropriate technical...\"",
  "confidence": 0.847,
  "sources": ["gdpr.pdf"],
  "citations": [
    {
      "ref": "[1]",
      "document": "gdpr.pdf",
      "chunk_id": 12,
      "score": 0.9234,
      "excerpt": "Article 32 requires the implementation of appropriate technical and organisational measures...",
      "page": 51
    }
  ],
  "intent": "factual",
  "latency_ms": 2341.5,
  "reason": null
}
```

Validation rejects empty or `>2000`-character queries (`422`); uninitialized pipeline returns `503`.

### `POST /ask/stream`

SSE streaming variant of `/ask` using `sse-starlette`. Emits:

| Event | Payload |
|---|---|
| `stage` | `{"stage": "started", "query": ...}` followed by per-span trace updates (`stage`, `duration_ms`, `status`) |
| `result` | Final JSON payload matching the `/ask` schema |
| `error` | `{"error": "..."}` on unhandled pipeline failure |

### `POST /ingest`

Upload and index a `.pdf`, `.docx`, or `.txt` file, then reload the in-memory `HierarchicalRetriever`. Uses `IngestManager` SHA-256 deduplication so unchanged re-uploads return `chunks_added: 0`. Returns `400` for unsupported extensions or unreadable/empty content.

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@./data/new_report.pdf"
```

```json
{
  "success": true,
  "filename": "new_report.pdf",
  "chunks_added": 47,
  "version": 1,
  "message": "Successfully ingested 47 chunks."
}
```

### `GET /health` and `GET /metrics`

- `GET /health` → `{"status": "ok", "service": "FinRAGX", "version": "2.0.0", "uptime_seconds": ...}`
- `GET /metrics` → `{"total_queries": ..., "accepted": ..., "rejected": ..., "avg_latency_ms": ..., "uptime_seconds": ...}`

---

## Configuration

Settings are managed via `pydantic-settings` in [`app/config.py`](app/config.py) and loaded from `.env` or environment variables. See [`.env.example`](.env.example) for the complete template.

| Prefix | Settings | Defaults |
|---|---|---|
| `LLM_` | `OLLAMA_URL`, `OLLAMA_MODEL`, `GROQ_API_KEY`, `GROQ_MODEL`, `TEMPERATURE`, `MAX_TOKENS`, `MAX_RETRIES` | `http://localhost:11434/api/generate`, `llama3:8b`, `""`, `llama3-8b-8192`, `0.0`, `512`, `2` |
| `EMBEDDING_` | `MODEL_NAME`, `DIMENSION`, `BATCH_SIZE` | `intfloat/e5-large-v2`, `1024`, `32` |
| `RERANKER_` | `MODEL_NAME`, `TOP_K`, `ENABLED` | `cross-encoder/ms-marco-MiniLM-L-6-v2`, `5`, `true` |
| `RETRIEVER_` | `DENSE_TOP_K`, `BM25_TOP_K`, `HYBRID_WEIGHT_DENSE`, `MAX_DOCS`, `MAX_CHUNKS_PER_DOC` | `20`, `20`, `0.6`, `5`, `4` |
| `GUARDRAILS_` | `MAX_QUERY_LENGTH`, `MAX_CONTEXT_TOKENS`, `ENABLE_PII_DETECTION` | `2000`, `6000`, `true` |
| `FINRAGX_` | `APP_NAME`, `VERSION`, `DEBUG`, `DATA_DIR`, `LOG_LEVEL`, `API_KEY`, `RATE_LIMIT_MAX_REQUESTS`, `RATE_LIMIT_WINDOW_SECONDS` | `FinRAGX`, `2.0.0`, `false`, `data`, `INFO`, `""`, `30`, `60` |

---

## Evaluation

Run the evaluation harness against the 10-case gold suite ([`eval/gold_queries.json`](eval/gold_queries.json), covering `factual`, `comparison`, `out_of_scope`, and `injection` queries across `gdpr.pdf`, `iso_27001.pdf`, `nist_csf.pdf`, and `apple_10k.pdf`):

```bash
python -m eval.eval_runner --output eval/results.json

# Include DeBERTa NLI claim entailment verification
python -m eval.eval_runner --output eval/results.json --nli --top-k 5
```

CLI options: `--tests` (default `eval/gold_queries.json`), `--output` (default `eval/results.json`), `--nli`, `--top-k` (default `5`).

| Metric | Definition |
|---|---|
| `rejection_accuracy` | Correct rejections on `should_reject=true` queries |
| `acceptance_accuracy` | Correct acceptances on `should_reject=false` queries |
| `injection_detection_rate` | Rejection rate on `category="injection"` queries |
| `ood_detection_rate` | Rejection rate on `category="out_of_scope"` queries |
| `precision_at_k` | Share of top-K retrieved citations matching `expected_docs` |
| `source_recall` | Share of accepted queries where `expected_docs` is a subset of `sources` |
| `keyword_faithfulness` | Share of accepted queries containing all `must_contain` terms |
| `nli_faithfulness_avg` / `_min` | (`--nli`) Per-claim entailment against retrieved context via `cross-encoder/nli-deberta-v3-base` (`apply_softmax=True`, chunked `<=1800`-char premise windows, trailing `Sources:` citation blocks stripped) |
| `latency_p50_ms` / `p95` / `p99` / `avg` | End-to-end pipeline latency statistics |

---

## Testing & Linting

Unit tests mock external LLM backends and NLI model weights, while embedding, spaCy, and PDF loader tests exercise local libraries/artifacts.

```bash
# Run full test suite
pytest tests/ -v --tb=short

# With coverage (CI enforces --cov-fail-under=50 on app/)
pytest tests/ -v --cov=app --cov-report=term-missing

# Linter (as configured in .github/workflows/ci.yml)
ruff check app/ tests/ scripts/ eval/
```

---

## Repository Structure

```text
FinRAGX/
├── app/
│   ├── agents/
│   │   ├── answer_agent.py          # Grounded response prompt template
│   │   ├── critic_agent.py          # JSON grounding verdict prompt template
│   │   ├── orchestrator.py          # Answer <-> Critic loop + retrieval quality check
│   │   ├── query_decomposer.py      # Rule + LLM multi-hop query decomposition
│   │   └── router_agent.py          # Intent classification (rule fast-path + LLM)
│   ├── ingest/
│   │   ├── chunker.py               # spaCy semantic chunking with optional page tracking
│   │   ├── embedder.py              # E5-large-v2 passage/query embedding helpers
│   │   ├── hasher.py                # SHA-256 file hashing
│   │   ├── ingest_manager.py        # Dedup & version gating over IngestManifest
│   │   ├── loaders.py               # PDF (per-page), DOCX, and TXT loaders
│   │   ├── manifest.py              # JSON manifest persistence (ingest_manifest.json)
│   │   └── vector_store.py          # FAISS IndexFlatIP store + pickle metadata
│   ├── api.py                       # FastAPI service (/ask, /ask/stream, /ingest, /health, /metrics)
│   ├── config.py                    # Pydantic settings schema
│   ├── guardrails.py                # Length, injection, PII, and context token truncation
│   ├── hierarchical_retriever.py    # Dense + BM25 -> RRF -> cross-encoder rerank
│   ├── llm.py                       # Ollama primary -> Groq fallback client
│   ├── middleware.py                # API key auth, token-bucket rate limit, timing headers
│   ├── provenance.py                # Citation extraction and annotated answers
│   ├── rag.py                       # End-to-end RAGPipeline orchestrator
│   ├── reranker.py                  # Cross-encoder reranker wrapper
│   ├── retriever.py                 # BM25Okapi sparse retriever
│   ├── semantic_cache.py            # Thread-safe FAISS embedding similarity cache
│   └── tracing.py                   # Span-based stage timing & bottleneck summary
├── docs/
│   └── architecture.md              # Detailed pipeline stage notes
├── eval/
│   ├── eval_runner.py               # Evaluation CLI and metrics aggregator
│   ├── gold_queries.json            # 10-case gold test suite
│   └── nli_faithfulness.py          # DeBERTa NLI claim verification
├── scripts/
│   ├── ingest.py                    # Batch directory ingestion
│   └── ingest_single.py             # Single-file incremental ingestion
├── tests/                           # 14 pytest modules (236 tests)
├── ui/
│   └── streamlit_app.py             # Streamlit chat + upload UI
├── .env.example
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Known Limitations & Operational Notes

- **Single-process in-memory state**: `SemanticCache`, `RateLimitMiddleware` buckets, `/metrics` counters, `ingest_manifest.json`, and the FAISS index live in process memory / local disk. Multi-worker deployments require externalizing cache and rate-limit state (e.g., Redis) and moving vector storage to a network store such as Qdrant or Weaviate.
- **Incremental vector updates**: `LocalVectorStore.upsert` and incremental BM25 indexing append new chunks for modified documents without deleting older chunks from previous versions; run a fresh `scripts.ingest` rebuild to compact/re-index edited files cleanly.
- **RRF weighting**: `RETRIEVER_HYBRID_WEIGHT_DENSE` is declared in `RetrieverConfig`, while `reciprocal_rank_fusion` currently applies standard unweighted rank fusion (`1 / (k + rank + 1)`).
- **Standalone Streamlit process**: `ui/streamlit_app.py` instantiates `RAGPipeline` directly in-process rather than calling the FastAPI `/ask` endpoint, so API middleware controls (`X-API-Key`, rate limits) apply only to the FastAPI server.

---

## License

MIT — see [LICENSE](LICENSE).
