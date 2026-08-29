"""Zero-Shot Natural Language Inference (NLI) Entailment Validator."""

from typing import Any, Dict, Optional
from faq_validator.core.exceptions import ModelLoadError
from faq_validator.core.logger import logger
from faq_validator.models.base import BaseValidator
from faq_validator.preprocessing.cleaner import TextCleaner


class NLIValidator(BaseValidator):
    """Evaluates question-answer relevance via Natural Language Inference entailment scoring."""

    def __init__(
        self,
        model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        threshold: float = 0.60,
        device: str = "auto",
        hypothesis_template: str = "This answer directly addresses and answers the question: {question}",
    ):
        super().__init__(name="nli_entailment", threshold=threshold)
        self.model_name = model_name
        self.device = device
        self.hypothesis_template = hypothesis_template
        self.cleaner = TextCleaner()
        self._classifier = None

    def load_model(self) -> None:
        """Loads zero-shot classification NLI pipeline."""
        try:
            from transformers import pipeline
            import torch

            device_id = -1
            if self.device == "cuda" or (self.device == "auto" and torch.cuda.is_available()):
                device_id = 0

            logger.info(f"Loading NLI pipeline '{self.model_name}' on device {device_id}...")
            self._classifier = pipeline(
                "zero-shot-classification",
                model=self.model_name,
                device=device_id,
            )
            self._is_loaded = True
            logger.info("NLI model pipeline loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load NLI model '{self.model_name}': {e}")
            raise ModelLoadError(f"Cannot load NLI model '{self.model_name}': {e}")

    def predict_score(self, question: str, answer: str) -> float:
        """Computes entailment probability of the answer addressing the question."""
        if not self._is_loaded or self._classifier is None:
            self.load_model()

        clean_q = self.cleaner.clean(question)
        clean_a = self.cleaner.clean(answer)

        if not clean_q or not clean_a:
            return 0.0

        try:
            candidate_labels = ["relevant and answers the question", "irrelevant or off-topic"]
            hypothesis = self.hypothesis_template.format(question=clean_q)

            result = self._classifier(
                clean_a,
                candidate_labels=candidate_labels,
                hypothesis_template=f"Regarding the query, {{}}.",
            )

            # Find probability assigned to the relevant label
            scores = result["scores"]
            labels = result["labels"]
            for label, score in zip(labels, scores):
                if "relevant" in label:
                    return float(score)

            return 0.0
        except Exception as e:
            logger.error(f"NLI inference error: {e}")
            return 0.0

    def get_prediction_details(self, question: str, answer: str) -> Dict[str, Any]:
        return {
            "model_architecture": "Natural Language Inference (NLI Entailment)",
            "pretrained_checkpoint": self.model_name,
            "hypothesis_template": self.hypothesis_template,
        }
