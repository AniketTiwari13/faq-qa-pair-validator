"""Multi-model ensemble and decision arbitration engine."""

import time
from typing import Dict, List, Optional
from faq_validator.core.config import AppConfig, settings
from faq_validator.core.logger import logger
from faq_validator.core.schemas import ModelScore, QAPair, ValidationResult, ValidationStatus
from faq_validator.models.base import BaseValidator
from faq_validator.models.bi_encoder import BiEncoderValidator
from faq_validator.models.cross_encoder import CrossEncoderValidator
from faq_validator.models.nli_validator import NLIValidator
from faq_validator.models.tfidf_validator import TFIDFValidator


class EnsembleValidator:
    """Combines lexical, dense semantic, cross-encoder, and NLI models for robust validation."""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or settings
        self.models: Dict[str, BaseValidator] = {}
        self._init_models()

    def _init_models(self) -> None:
        """Instantiates configured models according to system configuration."""
        cfg = self.config.models

        if cfg.tfidf.enabled:
            self.models["tfidf"] = TFIDFValidator(
                threshold=cfg.tfidf.similarity_threshold,
                ngram_range=tuple(cfg.tfidf.ngram_range),
                max_features=cfg.tfidf.max_features,
                sublinear_tf=cfg.tfidf.sublinear_tf,
            )

        if cfg.bi_encoder.enabled:
            self.models["bi_encoder"] = BiEncoderValidator(
                model_name=cfg.bi_encoder.model_name,
                threshold=cfg.bi_encoder.similarity_threshold,
                device=self.config.system.device,
                batch_size=cfg.bi_encoder.batch_size,
            )

        if cfg.cross_encoder.enabled:
            self.models["cross_encoder"] = CrossEncoderValidator(
                model_name=cfg.cross_encoder.model_name,
                threshold=cfg.cross_encoder.relevance_threshold,
                device=self.config.system.device,
                max_length=cfg.cross_encoder.max_length,
                batch_size=cfg.cross_encoder.batch_size,
            )

        if cfg.nli.enabled:
            self.models["nli"] = NLIValidator(
                model_name=cfg.nli.model_name,
                threshold=cfg.nli.entailment_threshold,
                device=self.config.system.device,
                hypothesis_template=cfg.nli.hypothesis_template,
            )

    def validate(self, pair: QAPair) -> ValidationResult:
        """Executes full ensemble validation pipeline for a single Question-Answer pair."""
        start_time = time.perf_counter()
        scores: Dict[str, ModelScore] = {}

        # Collect predictions from each enabled model
        for name, model in self.models.items():
            try:
                score_obj = model.validate(pair)
                scores[name] = score_obj
            except Exception as e:
                logger.error(f"Error running model '{name}': {e}")

        # Arbitrate decision using selected strategy
        strategy = self.config.ensemble.strategy
        confidence, status, reasoning = self._arbitrate(scores, strategy)
        total_latency = (time.perf_counter() - start_time) * 1000.0

        return ValidationResult(
            id=pair.id,
            question=pair.question,
            answer=pair.answer,
            status=status,
            confidence_score=round(confidence, 4),
            reasoning=reasoning,
            model_scores=scores,
            processing_time_ms=round(total_latency, 2),
        )

    def batch_validate(self, pairs: List[QAPair]) -> List[ValidationResult]:
        """Validates a collection of Question-Answer pairs."""
        return [self.validate(pair) for pair in pairs]

    def _arbitrate(
        self,
        scores: Dict[str, ModelScore],
        strategy: str = "weighted_vote",
    ) -> tuple[float, ValidationStatus, str]:
        """Calculates weighted consensus and generates interpretability summary."""
        if not scores:
            return 0.0, ValidationStatus.IRRELEVANT, "No validator models executed successfully."

        weights_cfg = self.config.ensemble.weights
        weights_map = {
            "tfidf": weights_cfg.tfidf,
            "bi_encoder": weights_cfg.bi_encoder,
            "cross_encoder": weights_cfg.cross_encoder,
            "nli": weights_cfg.nli,
        }

        # Calculate weighted average normalized score
        total_weight = 0.0
        weighted_sum = 0.0

        for name, score_obj in scores.items():
            w = weights_map.get(name, 0.25)
            weighted_sum += score_obj.normalized_score * w
            total_weight += w

        confidence = weighted_sum / total_weight if total_weight > 0 else 0.0
        threshold = self.config.ensemble.decision_threshold
        margin = self.config.ensemble.uncertainty_margin

        # Status determination with uncertainty band
        if confidence >= threshold + margin:
            status = ValidationStatus.RELEVANT
            reasoning_prefix = "High confidence relevant match."
        elif confidence < threshold - margin:
            status = ValidationStatus.IRRELEVANT
            reasoning_prefix = "High confidence irrelevant or off-topic."
        else:
            status = ValidationStatus.UNCERTAIN
            reasoning_prefix = "Borderline confidence; recommended for human curation review."

        # Construct granular explanatory string
        score_details = ", ".join(
            [f"{name.upper()}: {s.normalized_score:.2f} ({'✓' if s.is_relevant else '✗'})" for name, s in scores.items()]
        )
        reasoning = f"{reasoning_prefix} Combined Score: {confidence:.2f} [Threshold: {threshold:.2f}]. Model Breakdown -> {score_details}."

        return confidence, status, reasoning
