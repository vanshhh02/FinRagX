"""
Hybrid LLM backend with local-first fallback to cloud.

Supports:
- Ollama (local) as primary — no API cost, full privacy
- Groq (cloud) as fallback — when local is unavailable
- Structured logging for observability
- Configurable via environment variables
"""

from __future__ import annotations

import logging
import time

import requests

from app.config import get_config

logger = logging.getLogger(__name__)


# ---------------------------
# LOCAL OLLAMA CALL
# ---------------------------


def call_local(prompt: str) -> str:
    """Call local Ollama instance."""
    cfg = get_config().llm

    payload = {
        "model": cfg.ollama_model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": cfg.temperature,
            "num_predict": cfg.max_tokens,
            "top_p": 0.9,
        },
    }

    start = time.perf_counter()
    r = requests.post(cfg.ollama_url, json=payload, timeout=120)
    r.raise_for_status()
    elapsed_ms = (time.perf_counter() - start) * 1000

    response = r.json()["response"].strip()

    logger.info(
        "LLM call (local/ollama) completed",
        extra={
            "backend": "ollama",
            "model": cfg.ollama_model,
            "latency_ms": round(elapsed_ms, 1),
            "prompt_len": len(prompt),
            "response_len": len(response),
        },
    )

    return response


# ---------------------------
# GROQ CLOUD CALL
# ---------------------------


def call_groq(prompt: str) -> str:
    """Call Groq cloud API."""
    cfg = get_config().llm

    if not cfg.groq_api_key:
        raise RuntimeError("GROQ_API_KEY not set — cannot use cloud fallback")

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {cfg.groq_api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": cfg.groq_model,
        "messages": [
            {
                "role": "system",
                "content": "You are a precise enterprise compliance assistant.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
    }

    start = time.perf_counter()
    r = requests.post(url, headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    elapsed_ms = (time.perf_counter() - start) * 1000

    response = r.json()["choices"][0]["message"]["content"].strip()

    logger.info(
        "LLM call (cloud/groq) completed",
        extra={
            "backend": "groq",
            "model": cfg.groq_model,
            "latency_ms": round(elapsed_ms, 1),
            "prompt_len": len(prompt),
            "response_len": len(response),
        },
    )

    return response


# ---------------------------
# HYBRID LLM (LOCAL → CLOUD)
# ---------------------------


def llm(prompt: str) -> str:
    """
    Hybrid LLM call: tries local Ollama first, falls back to Groq cloud.

    Uses exponential backoff between retries.
    """
    cfg = get_config().llm
    local_error = None
    api_error = None

    # Try local first
    for attempt in range(cfg.max_retries):
        try:
            return call_local(prompt)
        except Exception as e:
            local_error = e
            wait = 2**attempt
            logger.warning(
                "Local LLM attempt %d/%d failed: %s — retrying in %ds",
                attempt + 1,
                cfg.max_retries,
                str(e)[:100],
                wait,
            )
            time.sleep(wait)

    # Fallback to Groq
    logger.info("Local LLM unavailable → switching to Groq cloud")

    for attempt in range(cfg.max_retries):
        try:
            return call_groq(prompt)
        except Exception as e:
            api_error = e
            wait = 2**attempt
            logger.warning(
                "Groq attempt %d/%d failed: %s — retrying in %ds",
                attempt + 1,
                cfg.max_retries,
                str(e)[:100],
                wait,
            )
            time.sleep(wait)

    raise RuntimeError(
        f"Both LLM backends failed after {cfg.max_retries} retries each:\n"
        f"Local error: {local_error}\n"
        f"Groq error: {api_error}"
    )
