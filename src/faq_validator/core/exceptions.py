"""Custom exceptions for the FAQ Validator package."""


class FAQValidatorError(Exception):
    """Base exception for all FAQ Validator errors."""
    pass


class ConfigurationError(FAQValidatorError):
    """Raised when configuration is invalid or missing."""
    pass


class PreprocessingError(FAQValidatorError):
    """Raised when text preprocessing fails."""
    pass


class ModelLoadError(FAQValidatorError):
    """Raised when a model fails to load or download."""
    pass


class InferenceError(FAQValidatorError):
    """Raised during model prediction/inference execution."""
    pass


class DataFormatError(FAQValidatorError):
    """Raised when input data does not match expected format or schema."""
    pass
