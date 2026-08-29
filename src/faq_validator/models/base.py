"""Abstract base class interface for all FAQ QA validators."""

from abc import ABC, abstractmethod
import time
from typing import Any, Dict, List
from faq_validator.core.schemas import ModelScore, QAPair


class BaseValidator(ABC):
    """Abstract Base Class defining the contract for all validator models."""

    def __init__(self, name: str, threshold: float = 0.5):
        self.name = name
        self.threshold = threshold
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        """Indicates whether underlying weights/models are in memory."""
        return self._is_loaded

    @abstractmethod
    def load_model(self) -> None:
        """Loads model weights, tokenizer, or index into memory."""
        pass

    @abstractmethod
    def predict_score(self, question: str, answer: str) -> float:
        """Computes continuous relevance score between 0.0 and 1.0.

        Args:
            question: Cleaned query text.
            answer: Cleaned candidate answer text.

        Returns:
            Normalized confidence score [0.0, 1.0].
        """
        pass

    def validate(self, pair: QAPair) -> ModelScore:
        """Validates a single Question-Answer pair and returns structured score."""
        if not self.is_loaded:
            self.load_model()

        start_time = time.perf_counter()
        score = self.predict_score(pair.question, pair.answer)
        latency = (time.perf_counter() - start_time) * 1000.0

        normalized_score = max(0.0, min(1.0, float(score)))
        is_relevant = normalized_score >= self.threshold

        return ModelScore(
            model_name=self.name,
            raw_score=float(score),
            normalized_score=normalized_score,
            threshold=self.threshold,
            is_relevant=is_relevant,
            latency_ms=round(latency, 2),
            details=self.get_prediction_details(pair.question, pair.answer),
        )

    def batch_validate(self, pairs: List[QAPair]) -> List[ModelScore]:
        """Validates a batch of QA pairs."""
        return [self.validate(pair) for pair in pairs]

    def get_prediction_details(self, question: str, answer: str) -> Dict[str, Any]:
        """Optional hook for subclasses to return intermediate explanations."""
        return {}
