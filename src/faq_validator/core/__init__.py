"""Core submodule containing schemas, configuration, logging, and exceptions."""

from faq_validator.core.schemas import (
    QAPair,
    ValidationResult,
    ValidationStatus,
    ModelScore,
    BatchValidationRequest,
    BatchValidationResponse,
)
from faq_validator.core.config import AppConfig, settings
from faq_validator.core.logger import setup_logger, logger
from faq_validator.core.exceptions import FAQValidatorError

__all__ = [
    "QAPair",
    "ValidationResult",
    "ValidationStatus",
    "ModelScore",
    "BatchValidationRequest",
    "BatchValidationResponse",
    "AppConfig",
    "settings",
    "setup_logger",
    "logger",
    "FAQValidatorError",
]
