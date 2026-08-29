"""Cross-Encoder joint-attention validator for high-precision QA pair classification."""

import math
from typing import Any, Dict, List, Optional

from faq_validator.core.exceptions import ModelLoadError
from faq_validator.core.logger import logger
from faq_validator.models.base import BaseValidator
from faq_validator.preprocessing.cleaner import TextCleaner


class CrossEncoderValidator(BaseValidator):
    """Full self-attention Cross-Encoder validator specifically fine-tuned for passage relevance."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        threshold: float = 0.50,
        device: str = "auto",
        max_length: int = 256,
        batch_size: int = 32,
    ):
        super().__init__(name="cross_encoder_reranker", threshold=threshold)
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.cleaner = TextCleaner()
        self._model = None

    def load_model(self) -> None:
        """Loads pre-trained CrossEncoder model."""
        try:
            from sentence_transformers import CrossEncoder
            import torch

            target_device = self.device
            if target_device == "auto":
                target_device = "cuda" if torch.cuda.is_available() else "cpu"

            logger.info(f"Loading CrossEncoder model '{self.model_name}' on device '{target_device}'...")
            self._model = CrossEncoder(
                self.model_name,
                max_length=self.max_length,
                device=target_device,
            )
            self._is_loaded = True
            logger.info("CrossEncoder model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load CrossEncoder model '{self.model_name}': {e}")
            raise ModelLoadError(f"Cannot load CrossEncoder '{self.model_name}': {e}")

    def predict_score(self, question: str, answer: str) -> float:
        """Computes joint attention relevance logit and applies sigmoid calibration."""
        if not self._is_loaded or self._model is None:
            self.load_model()

        clean_q = self.cleaner.clean(question)
        clean_a = self.cleaner.clean(answer)

        if not clean_q or not clean_a:
            return 0.0

        try:
            raw_score = self._model.predict([[clean_q, clean_a]], show_progress_bar=False)[0]
            # Convert raw logit to calibrated probability via Sigmoid: 1 / (1 + exp(-x))
            prob = 1.0 / (1.0 + math.exp(-float(raw_score)))
            return max(0.0, min(1.0, prob))
        except Exception as e:
            logger.error(f"CrossEncoder inference error: {e}")
            return 0.0

    def batch_predict(self, pairs: List[tuple]) -> List[float]:
        """Runs joint attention cross-encoding over a batch of pairs."""
        if not self._is_loaded or self._model is None:
            self.load_model()

        cleaned_pairs = [[self.cleaner.clean(p[0]), self.cleaner.clean(p[1])] for p in pairs]
        raw_scores = self._model.predict(cleaned_pairs, batch_size=self.batch_size, show_progress_bar=False)

        probs = [1.0 / (1.0 + math.exp(-float(s))) for s in raw_scores]
        return [max(0.0, min(1.0, p)) for p in probs]

    def get_prediction_details(self, question: str, answer: str) -> Dict[str, Any]:
        return {
            "model_architecture": "Cross-Encoder (Full Joint Attention)",
            "pretrained_checkpoint": self.model_name,
            "max_sequence_length": self.max_length,
        }
