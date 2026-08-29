"""FAQ Question-Answer Pair Validation Package.

A production-grade NLP system for determining whether FAQ answers
genuinely address and answer their corresponding questions using
lexical, semantic, cross-encoder, and NLI ensemble techniques.
"""

__version__ = "1.0.0"
__author__ = "NLP Project Contributors"

from faq_validator.core.schemas import QAPair, ValidationResult, ValidationStatus
from faq_validator.models.ensemble import EnsembleValidator

__all__ = [
    "QAPair",
    "ValidationResult",
    "ValidationStatus",
    "EnsembleValidator",
    "__version__",
]
