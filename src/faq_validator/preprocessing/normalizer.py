"""Text normalization including casing, contractions, and punctuation handling."""

import re
from typing import Dict


class TextNormalizer:
    """Handles linguistic normalization like contractions expansion and punctuation styling."""

    CONTRACTIONS_MAP: Dict[str, str] = {
        "can't": "cannot",
        "won't": "will not",
        "n't": " not",
        "i'm": "i am",
        "it's": "it is",
        "he's": "he is",
        "she's": "she is",
        "that's": "that is",
        "what's": "what is",
        "where's": "where is",
        "how's": "how is",
        "'ve": " have",
        "'re": " are",
        "'d": " would",
        "'ll": " will",
    }

    def __init__(self, lowercase: bool = True, expand_contractions: bool = True):
        self.lowercase = lowercase
        self.expand_contractions = expand_contractions

    def expand(self, text: str) -> str:
        """Expands English conversational contractions."""
        if not self.expand_contractions or not text:
            return text

        normalized = text
        for contraction, expansion in self.CONTRACTIONS_MAP.items():
            pattern = re.compile(re.escape(contraction), re.IGNORECASE)
            normalized = pattern.sub(expansion, normalized)
        return normalized

    def normalize(self, text: str) -> str:
        """Executes casing normalization and contraction expansion."""
        if not text:
            return ""

        result = self.expand(text)
        if self.lowercase:
            result = result.lower()
        return result
