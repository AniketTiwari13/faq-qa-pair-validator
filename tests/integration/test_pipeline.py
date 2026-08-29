"""Integration tests for end-to-end QA validation pipeline."""

from faq_validator.core.schemas import QAPair, ValidationStatus
from faq_validator.models.ensemble import EnsembleValidator


def test_full_pipeline_single_pair(sample_relevant_pair: QAPair):
    validator = EnsembleValidator()
    result = validator.validate(sample_relevant_pair)

    assert result.question == sample_relevant_pair.question
    assert result.answer == sample_relevant_pair.answer
    assert result.status in [ValidationStatus.RELEVANT, ValidationStatus.IRRELEVANT, ValidationStatus.UNCERTAIN]
    assert 0.0 <= result.confidence_score <= 1.0
    assert result.processing_time_ms > 0.0
    assert len(result.reasoning) > 0


def test_full_pipeline_batch():
    validator = EnsembleValidator()
    pairs = [
        QAPair(id="1", question="How do I reset my password?", answer="Go to account settings and select Reset Password."),
        QAPair(id="2", question="Where are your servers?", answer="Our servers are located in Virginia."),
    ]
    results = validator.batch_validate(pairs)
    assert len(results) == 2
    assert results[0].id == "1"
    assert results[1].id == "2"
