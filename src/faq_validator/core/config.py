"""Configuration manager reading YAML settings and environment variables."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings

from faq_validator.core.exceptions import ConfigurationError


class SystemConfig(BaseModel):
    environment: str = "development"
    log_level: str = "INFO"
    device: str = "auto"
    cache_dir: str = "./models/cache"


class PreprocessingConfig(BaseModel):
    lowercase: bool = True
    remove_punctuation: bool = False
    remove_html_tags: bool = True
    normalize_whitespace: bool = True
    strip_accents: bool = True
    min_question_length_tokens: int = 2
    min_answer_length_tokens: int = 2


class TFIDFConfig(BaseModel):
    enabled: bool = True
    ngram_range: List[int] = Field(default_factory=lambda: [1, 2])
    max_features: int = 10000
    sublinear_tf: bool = True
    similarity_threshold: float = 0.30


class BiEncoderConfig(BaseModel):
    enabled: bool = True
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 32
    normalize_embeddings: bool = True
    similarity_metric: str = "cosine"
    similarity_threshold: float = 0.65


class CrossEncoderConfig(BaseModel):
    enabled: bool = True
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    batch_size: int = 32
    max_length: int = 256
    relevance_threshold: float = 0.50


class NLIConfig(BaseModel):
    enabled: bool = True
    model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    hypothesis_template: str = "This text provides a direct and valid answer to the question."
    batch_size: int = 16
    entailment_threshold: float = 0.60


class ModelsConfig(BaseModel):
    tfidf: TFIDFConfig = Field(default_factory=TFIDFConfig)
    bi_encoder: BiEncoderConfig = Field(default_factory=BiEncoderConfig)
    cross_encoder: CrossEncoderConfig = Field(default_factory=CrossEncoderConfig)
    nli: NLIConfig = Field(default_factory=NLIConfig)


class EnsembleWeights(BaseModel):
    tfidf: float = 0.15
    bi_encoder: float = 0.35
    cross_encoder: float = 0.35
    nli: float = 0.15


class EnsembleConfig(BaseModel):
    strategy: str = "weighted_vote"
    weights: EnsembleWeights = Field(default_factory=EnsembleWeights)
    decision_threshold: float = 0.55
    uncertainty_margin: float = 0.10


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    title: str = "FAQ QA Pair Validation API"
    version: str = "1.0.0"
    description: str = "RESTful API for verifying semantic relevance and alignment of FAQ Question-Answer pairs."
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])
    rate_limit: str = "100/minute"


class AppConfig(BaseSettings):
    system: SystemConfig = Field(default_factory=SystemConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    ensemble: EnsembleConfig = Field(default_factory=EnsembleConfig)
    api: APIConfig = Field(default_factory=APIConfig)

    @classmethod
    def load_from_yaml(cls, path: Optional[str] = None) -> "AppConfig":
        """Loads configuration from YAML file with environment variable overrides."""
        default_path = Path("config/default_config.yaml")
        config_path = Path(path) if path else default_path

        data: Dict[str, Any] = {}
        if config_path.exists():
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            except Exception as e:
                raise ConfigurationError(f"Failed to parse config file {config_path}: {e}")

        # Environment variable overrides
        if "TORCH_DEVICE" in os.environ:
            data.setdefault("system", {})["device"] = os.environ["TORCH_DEVICE"]
        if "LOG_LEVEL" in os.environ:
            data.setdefault("system", {})["log_level"] = os.environ["LOG_LEVEL"]
        if "DEFAULT_VALIDATOR" in os.environ:
            data.setdefault("ensemble", {})["strategy"] = os.environ["DEFAULT_VALIDATOR"]

        return cls(**data)


# Global singleton config
settings = AppConfig.load_from_yaml()
