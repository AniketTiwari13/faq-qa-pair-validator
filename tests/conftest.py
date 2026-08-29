"""Pytest test configuration and shared fixtures."""

import pytest
from faq_validator.core.schemas import QAPair
from faq_validator.models.tfidf_validator import TFIDFValidator
from faq_validator.preprocessing.cleaner import TextCleaner
from faq_validator.preprocessing.normalizer import TextNormalizer
from faq_validator.preprocessing.tokenizer import SimpleTokenizer


@pytest.fixture
def sample_relevant_pair() -> QAPair:
    return QAPair(
        id="test-rel-01",
        question="How do I reset my password?",
        answer="Go to account settings and select Reset Password.",
    )


@pytest.fixture
def sample_irrelevant_pair() -> QAPair:
    return QAPair(
        id="test-irrel-01",
        question="How do I update my payment method?",
        answer="Our servers are located in North America and Western Europe.",
    )


@pytest.fixture
def text_cleaner() -> TextCleaner:
    return TextCleaner()


@pytest.fixture
def text_normalizer() -> TextNormalizer:
    return TextNormalizer()


@pytest.fixture
def tokenizer() -> SimpleTokenizer:
    return SimpleTokenizer()


@pytest.fixture
def tfidf_validator() -> TFIDFValidator:
    validator = TFIDFValidator()
    validator.load_model()
    return validator
