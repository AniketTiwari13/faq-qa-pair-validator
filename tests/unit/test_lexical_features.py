"""Unit tests for lexical overlap and statistical feature extractors."""

from faq_validator.features.lexical import LexicalFeatures
from faq_validator.features.statistical import StatisticalFeatures


def test_jaccard_similarity():
    extractor = LexicalFeatures()
    set_a = {"reset", "password", "account"}
    set_b = {"reset", "password", "settings"}
    sim = extractor.jaccard_similarity(set_a, set_b)
    # Intersection = 2, Union = 4 -> 0.5
    assert sim == 0.5


def test_jaccard_empty_sets():
    extractor = LexicalFeatures()
    assert extractor.jaccard_similarity(set(), {"test"}) == 0.0


def test_containment_ratio():
    extractor = LexicalFeatures()
    q_set = {"reset", "password"}
    a_set = {"go", "account", "settings", "select", "reset", "password"}
    containment = extractor.containment_ratio(q_set, a_set)
    assert containment == 1.0


def test_statistical_features_question_type():
    stats = StatisticalFeatures()
    q1 = "How do I reset my password?"
    q2 = "Can I cancel my subscription?"
    q3 = "Why is my card declining?"

    assert stats.detect_question_type(q1) == "how_to"
    assert stats.detect_question_type(q2) == "boolean_yes_no"
    assert stats.detect_question_type(q3) == "why"
