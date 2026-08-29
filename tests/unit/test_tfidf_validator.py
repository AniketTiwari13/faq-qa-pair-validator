"""Unit tests for TF-IDF baseline validator."""

from faq_validator.core.schemas import QAPair
from faq_validator.models.tfidf_validator import TFIDFValidator


def test_tfidf_relevant_pair_scoring(sample_relevant_pair: QAPair, tfidf_validator: TFIDFValidator):
    score_obj = tfidf_validator.validate(sample_relevant_pair)
    assert score_obj.model_name == "tfidf_baseline"
    assert score_obj.normalized_score > 0.0
    assert score_obj.is_relevant is True  # Shares "reset" and "password"


def test_tfidf_irrelevant_pair_scoring(sample_irrelevant_pair: QAPair, tfidf_validator: TFIDFValidator):
    score_obj = tfidf_validator.validate(sample_irrelevant_pair)
    assert score_obj.normalized_score < 0.2
    assert score_obj.is_relevant is False


def test_tfidf_empty_inputs(tfidf_validator: TFIDFValidator):
    empty_pair = QAPair(question="   ", answer="   ")
    score = tfidf_validator.predict_score(empty_pair.question, empty_pair.answer)
    assert score == 0.0
