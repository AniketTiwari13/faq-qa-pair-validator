"""Dense Bi-Encoder semantic similarity validator using SentenceTransformers."""

from typing import Any, Dict, List, Optional
import numpy as np

from faq_validator.core.exceptions import ModelLoadError
from faq_validator.core.logger import logger
from faq_validator.models.base import BaseValidator
from faq_validator.preprocessing.cleaner import TextCleaner


class BiEncoderValidator(BaseValidator):
    """Dense embedding validator measuring cosine similarity in semantic vector space."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        threshold: float = 0.65,
        device: str = "auto",
        batch_size: int = 32,
    ):
        super().__init__(name="bi_encoder_semantic", threshold=threshold)
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.cleaner = TextCleaner()
        self._model = None

    def load_model(self) -> None:
        """Loads pre-trained SentenceTransformer weights."""
        try:
            from sentence_transformers import SentenceTransformer
            import torch

            target_device = self.device
            if target_device == "auto":
                target_device = "cuda" if torch.cuda.is_available() else "cpu"

            logger.info(f"Loading BiEncoder model '{self.model_name}' on device '{target_device}'...")
            self._model = SentenceTransformer(self.model_name, device=target_device)
            self._is_loaded = True
            logger.info("BiEncoder model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load BiEncoder model '{self.model_name}': {e}")
            raise ModelLoadError(f"Cannot load BiEncoder '{self.model_name}': {e}")

    def predict_score(self, question: str, answer: str) -> float:
        """Encodes question and answer independently, then computes cosine similarity."""
        if not self._is_loaded or self._model is None:
            self.load_model()

        clean_q = self.cleaner.clean(question)
        clean_a = self.cleaner.clean(answer)

        if not clean_q or not clean_a:
            return 0.0

        try:
            embeddings = self._model.encode(
                [clean_q, clean_a],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            # Dot product of L2-normalized vectors is exact cosine similarity
            cos_sim = float(np.dot(embeddings[0], embeddings[1]))
            # Bound in [0.0, 1.0] for sentence similarity
            return max(0.0, min(1.0, cos_sim))
        except Exception as e:
            logger.error(f"BiEncoder inference error: {e}")
            return 0.0

    def batch_predict(self, pairs: List[tuple]) -> List[float]:
        """Encodes multiple pairs in batches for high throughput."""
        if not self._is_loaded or self._model is None:
            self.load_model()

        questions = [self.cleaner.clean(p[0]) for p in pairs]
        answers = [self.cleaner.clean(p[1]) for p in pairs]

        q_embeds = self._model.encode(questions, normalize_embeddings=True, batch_size=self.batch_size)
        a_embeds = self._model.encode(answers, normalize_embeddings=True, batch_size=self.batch_size)

        scores = [float(np.dot(q_embeds[i], a_embeds[i])) for i in range(len(pairs))]
        return [max(0.0, min(1.0, s)) for s in scores]

    def get_prediction_details(self, question: str, answer: str) -> Dict[str, Any]:
        return {
            "model_architecture": "Bi-Encoder (Dual Transformer)",
            "pretrained_checkpoint": self.model_name,
            "embedding_dimension": 384 if "MiniLM" in self.model_name else "Unknown",
        }
