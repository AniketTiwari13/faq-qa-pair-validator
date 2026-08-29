"""FastAPI route definitions for FAQ validation service."""

import time
from typing import Any, Dict
from fastapi import APIRouter, HTTPException, status

from faq_validator.core.logger import logger
from faq_validator.core.schemas import (
    BatchValidationRequest,
    BatchValidationResponse,
    QAPair,
    ValidationResult,
    ValidationStatus,
)
from faq_validator.models.ensemble import EnsembleValidator

router = APIRouter(prefix="/api/v1", tags=["FAQ Validation"])
validator_instance: EnsembleValidator = None


def get_validator() -> EnsembleValidator:
    """Dependency getter for singleton validator."""
    global validator_instance
    if validator_instance is None:
        validator_instance = EnsembleValidator()
    return validator_instance


@router.get("/health", status_code=status.HTTP_200_OK)
async def health_check() -> Dict[str, Any]:
    """Returns service health status and loaded model configurations."""
    val = get_validator()
    loaded_models = {k: v.is_loaded for k, v in val.models.items()}
    return {
        "status": "healthy",
        "service": "FAQ QA Pair Validator",
        "version": "1.0.0",
        "models_status": loaded_models,
    }


@router.get("/models", status_code=status.HTTP_200_OK)
async def get_models_info() -> Dict[str, Any]:
    """Returns active models, thresholds, and ensemble weights."""
    val = get_validator()
    models_info = {}
    for name, m in val.models.items():
        models_info[name] = {
            "name": m.name,
            "threshold": m.threshold,
            "is_loaded": m.is_loaded,
        }
    return {
        "strategy": val.config.ensemble.strategy,
        "decision_threshold": val.config.ensemble.decision_threshold,
        "models": models_info,
    }


@router.post("/validate", response_model=ValidationResult, status_code=status.HTTP_200_OK)
async def validate_single_pair(pair: QAPair) -> ValidationResult:
    """Validates a single Question-Answer pair for semantic relevance."""
    try:
        val = get_validator()
        return val.validate(pair)
    except Exception as e:
        logger.error(f"Validation API error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Validation failed: {str(e)}",
        )


@router.post("/batch-validate", response_model=BatchValidationResponse, status_code=status.HTTP_200_OK)
async def validate_batch(request: BatchValidationRequest) -> BatchValidationResponse:
    """Validates a list of Question-Answer pairs in a single request."""
    try:
        start_time = time.perf_counter()
        val = get_validator()
        results = val.batch_validate(request.pairs)
        total_time = (time.perf_counter() - start_time) * 1000.0

        rel_count = sum(1 for r in results if r.status == ValidationStatus.RELEVANT)
        irrel_count = sum(1 for r in results if r.status == ValidationStatus.IRRELEVANT)
        uncert_count = sum(1 for r in results if r.status == ValidationStatus.UNCERTAIN)

        return BatchValidationResponse(
            total_processed=len(results),
            relevant_count=rel_count,
            irrelevant_count=irrel_count,
            uncertain_count=uncert_count,
            results=results,
            total_latency_ms=round(total_time, 2),
        )
    except Exception as e:
        logger.error(f"Batch validation API error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch validation failed: {str(e)}",
        )
