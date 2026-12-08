"""
NLI-based faithfulness evaluation using DeBERTa.

Uses a Natural Language Inference (NLI) model to verify whether
each claim in a generated answer is supported by the retrieved context,
replacing simple keyword matching with semantic entailment checking.

Model: cross-encoder/nli-deberta-v3-base
Default labels: contradiction (0), entailment (1), neutral (2)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

# Lazy-loaded singleton
_nli_model: CrossEncoder | None = None

# Default label indices for cross-encoder/nli-deberta-v3-base
CONTRADICTION = 0
ENTAILMENT = 1
NEUTRAL = 2


def _get_nli_model() -> CrossEncoder:
    """Load the NLI model (lazy, singleton)."""
    global _nli_model
    if _nli_model is None:
        logger.info("Loading NLI model: cross-encoder/nli-deberta-v3-base")
        _nli_model = CrossEncoder("cross-encoder/nli-deberta-v3-base")
    return _nli_model


def _resolve_label_indices(model: CrossEncoder) -> tuple[int, int, int]:
    """Resolve (contradiction, entailment, neutral) indices from model config."""
    config = getattr(model, "config", None)
    id2label = getattr(config, "id2label", None)
    if isinstance(id2label, dict):
        mapped: dict[str, int] = {}
        for raw_idx, raw_name in id2label.items():
            if not isinstance(raw_name, str):
                continue
            name = raw_name.strip().lower()
            if "contradict" in name:
                mapped["contradiction"] = int(raw_idx)
            elif "entail" in name:
                mapped["entailment"] = int(raw_idx)
            elif "neutral" in name:
                mapped["neutral"] = int(raw_idx)
        if len(mapped) == 3:
            return (
                mapped["contradiction"],
                mapped["entailment"],
                mapped["neutral"],
            )
    return CONTRADICTION, ENTAILMENT, NEUTRAL


def _softmax_if_logits(scores: np.ndarray) -> np.ndarray:
    """Convert raw logits to probabilities if scores are not already normalized."""
    arr = np.asarray(scores, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr

    is_prob = bool(
        np.all(arr >= -1e-6) and np.allclose(arr.sum(axis=-1), 1.0, atol=1e-2)
    )
    if is_prob:
        return np.clip(arr, 0.0, 1.0)

    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)


def _predict_probabilities(
    model: CrossEncoder,
    pairs: list[tuple[str, str]],
) -> np.ndarray:
    """Run CrossEncoder prediction and ensure softmax probability outputs."""
    try:
        raw_scores = model.predict(pairs, apply_softmax=True)
    except TypeError:
        raw_scores = model.predict(pairs)
    return _softmax_if_logits(raw_scores)


def _split_long_passage(
    text: str,
    max_chars: int = 1800,
    overlap: int = 200,
) -> list[str]:
    """Split a long passage into overlapping windows that fit NLI token limits."""
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    windows: list[str] = []
    start = 0
    step_guard = max(1, max_chars - overlap)
    while start < len(clean):
        end = min(len(clean), start + max_chars)
        if end < len(clean):
            split_at = clean.rfind(" ", start + step_guard // 2, end)
            if split_at > start:
                end = split_at
        window = clean[start:end].strip()
        if window:
            windows.append(window)
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return windows


def _prepare_passages(
    context: str | list[str],
    max_chars: int = 1800,
    overlap: int = 200,
) -> list[str]:
    """Normalize string or list context into bounded-length NLI premise passages."""
    raw_items = [context] if isinstance(context, str) else list(context)
    passages: list[str] = []
    for item in raw_items:
        if isinstance(item, str) and item.strip():
            passages.extend(
                _split_long_passage(item, max_chars=max_chars, overlap=overlap)
            )
    return passages


@dataclass
class ClaimVerification:
    """Result of verifying a single claim against context."""

    claim: str
    label: str  # "entailment", "neutral", "contradiction"
    confidence: float
    entailment_score: float
    contradiction_score: float


@dataclass
class FaithfulnessResult:
    """Full faithfulness evaluation of an answer."""

    answer: str
    num_claims: int
    num_supported: int
    num_neutral: int
    num_contradicted: int
    faithfulness_score: float  # fraction of supported claims
    claim_details: list[ClaimVerification] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "num_claims": self.num_claims,
            "num_supported": self.num_supported,
            "num_neutral": self.num_neutral,
            "num_contradicted": self.num_contradicted,
            "faithfulness_score": round(self.faithfulness_score, 4),
            "claims": [
                {
                    "claim": c.claim[:200],
                    "label": c.label,
                    "confidence": round(c.confidence, 4),
                }
                for c in self.claim_details
            ],
        }


def extract_claims(answer: str) -> list[str]:
    """
    Extract individual claims from an answer for verification.

    Strips trailing provenance citation blocks, splits into sentences,
    and filters short fragments, citation lines, and headers.
    """
    if not answer or not answer.strip():
        return []

    # Strip trailing provenance block appended by ProvenanceTrace
    body = re.split(r"\n\s*Sources:\s*\n(?=\[\d+\])", answer.strip(), maxsplit=1)[0]

    # Split on sentence boundaries or blank-line paragraph breaks
    raw_sentences = re.split(r"(?<=[.!?])\s+|\n\s*\n+", body.strip())

    claims = []
    for sent in raw_sentences:
        sent = sent.strip()
        if len(sent) < 15:
            continue
        if re.match(r"^\[?\d+\]", sent):
            continue
        if sent.endswith(":") or sent.startswith("Sources:"):
            continue
        claims.append(sent)

    return claims


def verify_faithfulness(
    answer: str,
    context: str | list[str],
    threshold_entail: float = 0.7,
) -> FaithfulnessResult:
    """
    Verify whether an answer is faithful to the given context using NLI.

    For each claim in the answer, checks whether any passage in the context
    entails, contradicts, or is neutral toward the claim.

    Args:
        answer: The generated answer text.
        context: Retrieved context as a string or list of chunk strings.
        threshold_entail: Minimum entailment probability to count as "supported".

    Returns:
        FaithfulnessResult with per-claim details and aggregate score.
    """
    claims = extract_claims(answer)
    if not claims:
        return FaithfulnessResult(
            answer=answer,
            num_claims=0,
            num_supported=0,
            num_neutral=0,
            num_contradicted=0,
            faithfulness_score=1.0,  # No claims = vacuously faithful
        )

    passages = _prepare_passages(context)
    if not passages:
        # Non-empty claims with no supporting context cannot be entailed
        details = [
            ClaimVerification(
                claim=claim,
                label="neutral",
                confidence=0.0,
                entailment_score=0.0,
                contradiction_score=0.0,
            )
            for claim in claims
        ]
        return FaithfulnessResult(
            answer=answer,
            num_claims=len(claims),
            num_supported=0,
            num_neutral=len(claims),
            num_contradicted=0,
            faithfulness_score=0.0,
            claim_details=details,
        )

    model = _get_nli_model()
    contra_idx, entail_idx, _neutral_idx = _resolve_label_indices(model)

    # Build (premise, hypothesis) pairs for every passage x claim
    pairs = [(passage, claim) for passage in passages for claim in claims]
    scores = _predict_probabilities(model, pairs)
    score_grid = scores.reshape(len(passages), len(claims), -1)

    details: list[ClaimVerification] = []
    supported = 0
    neutral = 0
    contradicted = 0

    for claim_idx, claim in enumerate(claims):
        claim_rows = score_grid[:, claim_idx, :]
        best_entail_p = int(np.argmax(claim_rows[:, entail_idx]))
        best_contra_p = int(np.argmax(claim_rows[:, contra_idx]))

        max_entail = float(claim_rows[best_entail_p, entail_idx])
        max_contra = float(claim_rows[best_contra_p, contra_idx])

        if max_entail >= threshold_entail:
            selected_row = claim_rows[best_entail_p]
            label = "entailment"
            supported += 1
        elif max_contra >= threshold_entail:
            selected_row = claim_rows[best_contra_p]
            label = "contradiction"
            contradicted += 1
        else:
            selected_row = claim_rows[best_entail_p]
            label = "neutral"
            neutral += 1

        details.append(
            ClaimVerification(
                claim=claim,
                label=label,
                confidence=float(np.max(selected_row)),
                entailment_score=float(selected_row[entail_idx]),
                contradiction_score=float(selected_row[contra_idx]),
            )
        )

    faithfulness = supported / len(claims)

    return FaithfulnessResult(
        answer=answer,
        num_claims=len(claims),
        num_supported=supported,
        num_neutral=neutral,
        num_contradicted=contradicted,
        faithfulness_score=faithfulness,
        claim_details=details,
    )
