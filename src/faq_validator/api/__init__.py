"""API package for exposing FAQ QA Validation as a REST service."""

from faq_validator.api.app import app, create_app

__all__ = ["app", "create_app"]
