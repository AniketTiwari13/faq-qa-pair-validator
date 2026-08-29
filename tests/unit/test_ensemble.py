"""Unit tests for EnsembleValidator decision arbitration."""

from unittest.mock import MagicMock
from faq_validator.core.schemas import ModelScore, QAPair, ValidationStatus
from faq_validator.models.ensemble import EnsembleValidator


def test_ensemble_arbitration_high_confidence():
    ensemble = EnsembleValidator()
    # Mock model scores
    scores = {
        "tfidf": ModelScore(model_name="tfidf", raw_score=0.8, normalized_score=0.8, threshold=0.3, is_relevant=True),
        "bi_encoder": ModelScore(model_name="bi_encoder", raw_score=0.85, normalized_score=0.85, threshold=0.65, is_relevant=True),
        "cross_encoder": ModelScore(model_name="cross_encoder", raw_score=0.9, normalized_score=0.9, threshold=0.5, is_relevant=True),
    }

    conf, status, reasoning = ensemble._arbitrate(scores)
    assert status == ValidationStatus.RELEVANT
    assert conf > 0.70
    assert "Combined Score" in reasoning


def test_ensemble_arbitration_irrelevant():
    ensemble = EnsembleValidator()
    scores = {
        "tfidf": ModelScore(model_name="tfidf", raw_score=0.05, normalized_score=0.05, threshold=0.3, is_relevant=False),
        "bi_encoder": ModelScore(model_name="bi_encoder", raw_score=0.1, normalized_score=0.1, threshold=0.65, is_relevant=False),
        "cross_encoder": ModelScore(model_name="cross_encoder", raw_score=0.08, normalized_score=0.08, threshold=0.5, is_relevant=False),
    }

    conf, status, reasoning = ensemble._arbitrate(scores)
    assert status == ValidationStatus.IRRELEVANT
    assert conf < 0.20
