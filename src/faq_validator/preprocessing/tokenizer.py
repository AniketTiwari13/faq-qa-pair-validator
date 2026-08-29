"""Tokenization and lexical filtering utilities."""

import re
from typing import List, Set


class SimpleTokenizer:
    """Lightweight regex-based word tokenizer with stopword filtering."""

    # Default common English stopwords (free of external download dependency)
    DEFAULT_STOPWORDS: Set[str] = {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
        "below", "between", "both", "but", "by", "can", "cannot", "could", "couldn't",
        "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
        "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
        "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
        "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
        "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
        "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
        "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
        "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
        "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
        "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
        "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
        "they've", "this", "those", "through", "to", "too", "under", "until", "up",
        "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
        "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
        "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
        "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
        "yourself", "yourselves"
    }

    WORD_PATTERN = re.compile(r"\b\w+\b")

    def __init__(self, remove_stopwords: bool = False, custom_stopwords: Set[str] = None):
        self.remove_stopwords = remove_stopwords
        self.stopwords = custom_stopwords if custom_stopwords is not None else self.DEFAULT_STOPWORDS

    def tokenize(self, text: str) -> List[str]:
        """Splits text into alphanumeric tokens."""
        if not text:
            return []
        tokens = self.WORD_PATTERN.findall(text.lower())
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stopwords]
        return tokens

    def get_token_set(self, text: str) -> Set[str]:
        """Returns unique token set."""
        return set(self.tokenize(text))
