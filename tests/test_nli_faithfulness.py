"""Tests for eval/nli_faithfulness.py — NLI-based claim verification."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from eval.nli_faithfulness import (
    ClaimVerification,
    FaithfulnessResult,
    extract_claims,
    verify_faithfulness,
)

# ------------------------------------------------------------------
# extract_claims
# ------------------------------------------------------------------


class TestExtractClaims:
    def test_basic_sentence_splitting(self):
        answer = "GDPR requires encryption. Data must be protected. Access control is mandatory."
        claims = extract_claims(answer)
        assert len(claims) == 3

    def test_filters_short_fragments(self):
        answer = "Yes. GDPR requires organizations to implement encryption for personal data."
        claims = extract_claims(answer)
        # "Yes." is too short (< 15 chars), should be filtered
        assert all(len(c) >= 15 for c in claims)

    def test_filters_citation_lines(self):
        answer = (
            "GDPR requires encryption of personal data. "
            "[1] gdpr.pdf — Article 32 requires encryption."
        )
        claims = extract_claims(answer)
        assert not any(c.startswith("[1]") for c in claims)

    def test_filters_source_headers(self):
        answer = "GDPR requires encryption. Sources: See below."
        claims = extract_claims(answer)
        assert not any("Sources:" in c for c in claims)

    def test_strips_trailing_provenance_block(self):
        answer = (
            "GDPR requires encryption of personal data.\n\n"
            "Sources:\n"
            '[1] gdpr.pdf — "First citation sentence. Second citation sentence..."\n'
            '[2] iso_27001.pdf — "Another quoted sentence. Yet another sentence..."'
        )
        claims = extract_claims(answer)
        assert claims == ["GDPR requires encryption of personal data."]

    def test_empty_answer(self):
        assert extract_claims("") == []

    def test_single_claim(self):
        claims = extract_claims("Article 32 of GDPR mandates encryption of personal data.")
        assert len(claims) == 1


# ------------------------------------------------------------------
# FaithfulnessResult
# ------------------------------------------------------------------


class TestFaithfulnessResult:
    def test_to_dict_structure(self):
        result = FaithfulnessResult(
            answer="test answer",
            num_claims=3,
            num_supported=2,
            num_neutral=1,
            num_contradicted=0,
            faithfulness_score=0.6667,
            claim_details=[
                ClaimVerification(
                    claim="claim 1",
                    label="entailment",
                    confidence=0.95,
                    entailment_score=0.95,
                    contradiction_score=0.02,
                ),
            ],
        )
        d = result.to_dict()
        assert d["num_claims"] == 3
        assert d["num_supported"] == 2
        assert d["faithfulness_score"] == 0.6667
        assert len(d["claims"]) == 1
        assert d["claims"][0]["label"] == "entailment"


# ------------------------------------------------------------------
# verify_faithfulness (with mocked NLI model)
# ------------------------------------------------------------------


class TestVerifyFaithfulness:
    @patch("eval.nli_faithfulness._get_nli_model")
    def test_all_claims_supported(self, mock_get_model):
        """When NLI model returns high entailment for all claims (label index 1)."""
        mock_model = MagicMock()
        # Scores for cross-encoder/nli-deberta-v3-base: [contradiction, entailment, neutral]
        mock_model.predict.return_value = np.array([
            [0.01, 0.90, 0.09],  # claim 1: entailment
            [0.02, 0.90, 0.08],  # claim 2: entailment
        ])
        mock_get_model.return_value = mock_model

        result = verify_faithfulness(
            answer="GDPR requires encryption. Data must be protected.",
            context="Article 32 of GDPR requires encryption of personal data.",
            threshold_entail=0.7,
        )

        assert result.num_claims == 2
        assert result.num_supported == 2
        assert result.faithfulness_score == 1.0
        _, kwargs = mock_model.predict.call_args
        assert kwargs.get("apply_softmax") is True

    @patch("eval.nli_faithfulness._get_nli_model")
    def test_mixed_results(self, mock_get_model):
        """Mix of entailment, neutral, and contradiction."""
        mock_model = MagicMock()
        # [contradiction, entailment, neutral]
        mock_model.predict.return_value = np.array([
            [0.01, 0.90, 0.09],  # entailment
            [0.10, 0.10, 0.80],  # neutral
            [0.85, 0.05, 0.10],  # contradiction
        ])
        mock_get_model.return_value = mock_model

        result = verify_faithfulness(
            answer="Claim one is true. Claim two is unclear. Claim three is false.",
            context="Some context here.",
            threshold_entail=0.7,
        )

        assert result.num_supported == 1
        assert result.num_neutral == 1
        assert result.num_contradicted == 1
        assert result.faithfulness_score == pytest.approx(1 / 3, abs=0.01)

    @patch("eval.nli_faithfulness._get_nli_model")
    def test_raw_logits_are_softmax_normalized(self, mock_get_model):
        """Unnormalized logits from model/stub are converted to probabilities via softmax."""

        class StubModel:
            def predict(self, pairs):
                # Deliberately omit apply_softmax parameter and return raw logits:
                # high entailment (index 1) and high contradiction (index 0)
                return np.array([
                    [-2.0, 5.0, -2.0],
                    [5.0, -2.0, -2.0],
                ])

        mock_get_model.return_value = StubModel()

        result = verify_faithfulness(
            answer="Claim one is supported here. Claim two contradicts the source.",
            context="Reference context text.",
            threshold_entail=0.7,
        )

        assert result.num_supported == 1
        assert result.num_contradicted == 1
        assert result.claim_details[0].entailment_score > 0.99
        assert result.claim_details[0].entailment_score <= 1.0
        assert result.claim_details[1].contradiction_score > 0.99

    @patch("eval.nli_faithfulness._get_nli_model")
    def test_respects_explicit_id2label_mapping(self, mock_get_model):
        """Custom model config.id2label ordering overrides default indices."""
        mock_model = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}
        mock_model.predict.return_value = np.array([
            [0.02, 0.08, 0.90],  # entailment at index 2 per id2label
        ])
        mock_get_model.return_value = mock_model

        result = verify_faithfulness(
            answer="GDPR Article 32 mandates encryption for personal data protection.",
            context="Article 32 requires encryption.",
        )

        assert result.num_supported == 1
        assert result.claim_details[0].label == "entailment"

    @patch("eval.nli_faithfulness._get_nli_model")
    def test_multi_passage_finds_evidence_in_later_chunk(self, mock_get_model):
        """Claims supported by a later passage are marked entailed rather than truncated."""
        mock_model = MagicMock()
        # 2 passages x 1 claim = 2 pairs:
        # Passage 1 is neutral, Passage 2 strongly entails the claim.
        mock_model.predict.return_value = np.array([
            [0.10, 0.15, 0.75],
            [0.02, 0.92, 0.06],
        ])
        mock_get_model.return_value = mock_model

        result = verify_faithfulness(
            answer="NIST CSF defines the Identify function for asset management.",
            context=[
                "GDPR Article 32 covers encryption of personal data.",
                "NIST CSF includes the Identify function covering asset management.",
            ],
            threshold_entail=0.7,
        )

        assert result.num_claims == 1
        assert result.num_supported == 1
        assert result.faithfulness_score == 1.0

    @patch("eval.nli_faithfulness._get_nli_model")
    def test_long_string_context_is_chunked_instead_of_truncated(self, mock_get_model):
        """Content past 2000 characters is evaluated in additional premise windows."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([
            [0.10, 0.10, 0.80],
            [0.02, 0.91, 0.07],
        ])
        mock_get_model.return_value = mock_model

        long_context = ("Filler sentence about general compliance. " * 55) + (
            "Apple reported total revenue of 383 billion."
        )
        assert len(long_context) > 2000

        result = verify_faithfulness(
            answer="Apple reported total revenue of 383 billion.",
            context=long_context,
        )

        assert mock_model.predict.call_count == 1
        pairs_passed = mock_model.predict.call_args[0][0]
        assert len(pairs_passed) >= 2
        assert result.num_supported == 1

    @patch("eval.nli_faithfulness._get_nli_model")
    def test_empty_context_with_claims_is_unfaithful(self, mock_get_model):
        """Non-empty claims with empty context should score 0.0 without calling model."""
        mock_model = MagicMock()
        mock_get_model.return_value = mock_model

        result = verify_faithfulness(
            answer="GDPR requires encryption of personal data.",
            context="",
        )

        assert result.num_claims == 1
        assert result.num_supported == 0
        assert result.num_neutral == 1
        assert result.faithfulness_score == 0.0
        mock_model.predict.assert_not_called()

    @patch("eval.nli_faithfulness._get_nli_model")
    def test_empty_answer_returns_perfect_score(self, mock_get_model):
        """An empty answer has no claims, so it's vacuously faithful."""
        mock_model = MagicMock()
        mock_get_model.return_value = mock_model

        result = verify_faithfulness(answer="", context="Some context.")

        assert result.num_claims == 0
        assert result.faithfulness_score == 1.0
        mock_model.predict.assert_not_called()

    @patch("eval.nli_faithfulness._get_nli_model")
    def test_claim_details_populated(self, mock_get_model):
        mock_model = MagicMock()
        # [contradiction, entailment, neutral]
        mock_model.predict.return_value = np.array([
            [0.05, 0.85, 0.10],
        ])
        mock_get_model.return_value = mock_model

        result = verify_faithfulness(
            answer="GDPR Article 32 mandates encryption for personal data protection.",
            context="Article 32 requires encryption.",
        )

        assert len(result.claim_details) == 1
        detail = result.claim_details[0]
        assert detail.entailment_score == pytest.approx(0.85, abs=0.01)
        assert detail.contradiction_score == pytest.approx(0.05, abs=0.01)
        assert detail.label == "entailment"
