from sentence_transformers import SentenceTransformer

# Switch to a modern, high-quality embedding model
model = SentenceTransformer("intfloat/e5-large-v2")


def get_embedding(text: str, prefix: str = "passage") -> list[float]:
    """
    Generate a normalized embedding using E5-large-v2.

    E5 models require a task-specific prefix:
      - "passage" for documents/chunks being indexed
      - "query" for user queries at search time

    Args:
        text: The text to embed.
        prefix: Either "passage" (for documents) or "query" (for search queries).

    Returns:
        Normalized embedding vector as a list of floats.
    """
    formatted = f"{prefix}: {text}"
    emb = model.encode(formatted, normalize_embeddings=True)
    return emb.tolist()


def get_query_embedding(text: str) -> list[float]:
    """Convenience wrapper: embed a query with the correct 'query:' prefix."""
    return get_embedding(text, prefix="query")
