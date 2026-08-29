"""TF-IDF and lexical cosine similarity baseline validator."""

from typing import Any, Dict, List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from faq_validator.core.logger import logger
from faq_validator.features.lexical import LexicalFeatures
from faq_validator.models.base import BaseValidator
from faq_validator.preprocessing.cleaner import TextCleaner


class TFIDFValidator(BaseValidator):
    """Lexical baseline validator utilizing sublinear TF-IDF and Cosine Similarity."""

    def __init__(
        self,
        threshold: float = 0.30,
        ngram_range: tuple = (1, 2),
        max_features: int = 10000,
        sublinear_tf: bool = True,
    ):
        super().__init__(name="tfidf_baseline", threshold=threshold)
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf
        self.cleaner = TextCleaner()
        self.lexical_extractor = LexicalFeatures()
        self.vectorizer: Optional[TfidfVectorizer] = None

    def load_model(self) -> None:
        """Initializes the TF-IDF vectorizer configuration."""
        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            sublinear_tf=self.sublinear_tf,
            token_pattern=r"(?u)\b\w+\b",
        )
        self._is_loaded = True
        logger.info("TFIDFValidator initialized successfully.")

    def predict_score(self, question: str, answer: str) -> float:
        """Computes cosine similarity between TF-IDF representations of Q and A."""
        if not self._is_loaded or self.vectorizer is None:
            self.load_model()

        clean_q = self.cleaner.clean(question)
        clean_a = self.cleaner.clean(answer)

        if not clean_q or not clean_a:
            return 0.0

        try:
            # Fit-transform dynamically on the pair (or a corpus if pre-indexed)
            tfidf_matrix = self.vectorizer.fit_transform([clean_q, clean_a])
            sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            return float(sim)
        except Exception as e:
            logger.warning(f"Error computing TF-IDF similarity: {e}")
            return 0.0

    def get_prediction_details(self, question: str, answer: str) -> Dict[str, Any]:
        """Provides lexical overlap metrics alongside TF-IDF score."""
        clean_q = self.cleaner.clean(question)
        clean_a = self.cleaner.clean(answer)
        lexical = self.lexical_extractor.extract_features(clean_q, clean_a)
        return {
            "lexical_features": lexical,
            "method": "Dynamic Pair TF-IDF Cosine Similarity",
        }
