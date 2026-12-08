"""
Centralized configuration for FinRAGX.
Uses pydantic Settings for env-var validation with sensible defaults.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache


class EmbeddingConfig(BaseSettings):
    model_name: str = Field(
        default="intfloat/e5-large-v2",
        description="HuggingFace embedding model identifier",
    )
    dimension: int = Field(default=1024, description="Embedding vector dimension")
    batch_size: int = Field(default=32, description="Batch size for embedding")

    model_config = {"env_prefix": "EMBEDDING_"}


class RerankerConfig(BaseSettings):
    model_name: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder reranker model",
    )
    top_k: int = Field(
        default=5,
        description="Number of chunks to keep after reranking",
    )
    enabled: bool = Field(default=True, description="Enable/disable reranker stage")

    model_config = {"env_prefix": "RERANKER_"}


class RetrieverConfig(BaseSettings):
    dense_top_k: int = Field(default=20, description="Dense retrieval top-K")
    bm25_top_k: int = Field(default=20, description="BM25 retrieval top-K")
    hybrid_weight_dense: float = Field(
        default=0.6,
        description="Weight for dense scores in RRF fusion (0-1)",
    )
    max_docs: int = Field(default=5, description="Max source documents to return")
    max_chunks_per_doc: int = Field(
        default=4, description="Max chunks per source document"
    )

    model_config = {"env_prefix": "RETRIEVER_"}


class LLMConfig(BaseSettings):
    ollama_url: str = Field(
        default="http://localhost:11434/api/generate",
        description="Ollama API endpoint",
    )
    ollama_model: str = Field(default="llama3:8b", description="Ollama model name")

    groq_api_key: str = Field(default="", description="Groq cloud API key")
    groq_model: str = Field(default="llama3-8b-8192", description="Groq model name")

    temperature: float = Field(default=0.0, description="LLM temperature")
    max_tokens: int = Field(default=512, description="Max output tokens")
    max_retries: int = Field(default=2, description="Retries per LLM backend")

    model_config = {"env_prefix": "LLM_"}


class GuardrailsConfig(BaseSettings):
    max_query_length: int = Field(
        default=2000, description="Max characters in user query"
    )
    max_context_tokens: int = Field(
        default=6000, description="Max tokens in LLM context window"
    )
    enable_pii_detection: bool = Field(
        default=True, description="Scan queries for PII"
    )

    model_config = {"env_prefix": "GUARDRAILS_"}


class AppConfig(BaseSettings):
    """Root application configuration."""

    app_name: str = "FinRAGX"
    version: str = "2.0.0"
    debug: bool = Field(default=False, description="Enable debug mode")

    data_dir: str = Field(default="data", description="Data/index directory")
    log_level: str = Field(default="INFO", description="Logging level")

    api_key: str = Field(
        default="",
        description="API key for authentication (empty = auth disabled)",
    )
    rate_limit_max_requests: int = Field(
        default=30, description="Max requests per rate-limit window"
    )
    rate_limit_window_seconds: int = Field(
        default=60, description="Rate limit window in seconds"
    )

    embedding: EmbeddingConfig = EmbeddingConfig()
    reranker: RerankerConfig = RerankerConfig()
    retriever: RetrieverConfig = RetrieverConfig()
    llm: LLMConfig = LLMConfig()
    guardrails: GuardrailsConfig = GuardrailsConfig()

    model_config = {"env_prefix": "FINRAGX_", "env_file": ".env", "extra": "ignore"}


@lru_cache()
def get_config() -> AppConfig:
    """Singleton config — loaded once, cached forever."""
    return AppConfig()
