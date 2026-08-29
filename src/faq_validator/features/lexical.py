"""Lexical feature extractors and string similarity metrics."""

from typing import Dict, Set
from faq_validator.preprocessing.tokenizer import SimpleTokenizer


class LexicalFeatures:
    """Calculates lexical overlap, Jaccard, Dice, and containment metrics between QA pairs."""

    def __init__(self, tokenizer: SimpleTokenizer = None):
        self.tokenizer = tokenizer or SimpleTokenizer(remove_stopwords=True)

    def extract_features(self, question: str, answer: str) -> Dict[str, float]:
        """Extracts complete dictionary of lexical overlap metrics."""
        q_tokens = self.tokenizer.get_token_set(question)
        a_tokens = self.tokenizer.get_token_set(answer)

        jaccard = self.jaccard_similarity(q_tokens, a_tokens)
        dice = self.dice_coefficient(q_tokens, a_tokens)
        overlap = self.overlap_coefficient(q_tokens, a_tokens)
        containment = self.containment_ratio(q_tokens, a_tokens)

        return {
            "jaccard_similarity": jaccard,
            "dice_coefficient": dice,
            "overlap_coefficient": overlap,
            "question_containment_in_answer": containment,
            "question_token_count": float(len(q_tokens)),
            "answer_token_count": float(len(a_tokens)),
        }

    @staticmethod
    def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
        """Calculates Jaccard similarity index: |A ∩ B| / |A ∪ B|."""
        if not set_a or not set_b:
            return 0.0
        intersection = len(set_a & set_b)
        union = len(set_a | set_b)
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def dice_coefficient(set_a: Set[str], set_b: Set[str]) -> float:
        """Calculates Sørensen-Dice coefficient: 2 * |A ∩ B| / (|A| + |B|)."""
        if not set_a or not set_b:
            return 0.0
        intersection = len(set_a & set_b)
        total = len(set_a) + len(set_b)
        return (2.0 * intersection) / total if total > 0 else 0.0

    @staticmethod
    def overlap_coefficient(set_a: Set[str], set_b: Set[str]) -> float:
        """Calculates Overlap coefficient: |A ∩ B| / min(|A|, |B|)."""
        if not set_a or not set_b:
            return 0.0
        intersection = len(set_a & set_b)
        min_len = min(len(set_a), len(set_b))
        return intersection / min_len if min_len > 0 else 0.0

    @staticmethod
    def containment_ratio(question_set: Set[str], answer_set: Set[str]) -> float:
        """Percentage of question keywords present in the candidate answer."""
        if not question_set:
            return 0.0
        return len(question_set & answer_set) / len(question_set)
