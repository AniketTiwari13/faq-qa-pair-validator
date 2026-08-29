"""Unit tests for text cleaning and normalization modules."""

from faq_validator.preprocessing.cleaner import TextCleaner
from faq_validator.preprocessing.normalizer import TextNormalizer
from faq_validator.preprocessing.tokenizer import SimpleTokenizer


def test_cleaner_html_removal():
    cleaner = TextCleaner(remove_html=True)
    raw = "<p>Click <b>here</b> to reset your password &amp; continue.</p>"
    cleaned = cleaner.clean(raw)
    assert "<p>" not in cleaned
    assert "<b>" not in cleaned
    assert "&" in cleaned
    assert "Click here to reset your password & continue." == cleaned


def test_cleaner_whitespace_normalization():
    cleaner = TextCleaner()
    raw = "   How   do   I \n\n reset   my\tpassword?   "
    cleaned = cleaner.clean(raw)
    assert cleaned == "How do I reset my password?"


def test_normalizer_contractions():
    normalizer = TextNormalizer(lowercase=True, expand_contractions=True)
    raw = "I can't access my account and it's locked."
    normalized = normalizer.normalize(raw)
    assert "cannot" in normalized
    assert "it is" in normalized
    assert "i cannot access my account and it is locked." == normalized


def test_tokenizer_basic():
    tokenizer = SimpleTokenizer(remove_stopwords=False)
    tokens = tokenizer.tokenize("How do I reset my password?")
    assert "how" in tokens
    assert "reset" in tokens
    assert "password" in tokens


def test_tokenizer_stopword_removal():
    tokenizer = SimpleTokenizer(remove_stopwords=True)
    tokens = tokenizer.tokenize("How do I reset my password?")
    assert "reset" in tokens
    assert "password" in tokens
    assert "how" not in tokens
    assert "do" not in tokens
