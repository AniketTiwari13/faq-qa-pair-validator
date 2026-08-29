"""Pydantic data models and schemas for FAQ QA validation."""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ValidationStatus(str, Enum):
    """Validation outcome classification."""
    RELEVANT = "Relevant"
    IRRELEVANT = "Irrelevant"
    UNCERTAIN = "Uncertain / Review Required"


class QAPair(BaseModel):
    """Input Question-Answer pair data contract."""
    id: Optional[str] = Field(default=None, description="Unique identifier for the pair")
    question: str = Field(..., min_length=2, description="The user query or FAQ question")
    answer: str = Field(..., min_length=2, description="The candidate FAQ answer")
    category: Optional[str] = Field(default=None, description="Optional domain or FAQ category")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary metadata key-values")


class ModelScore(BaseModel):
    """Individual model score and breakdown."""
    model_name: str
    raw_score: float = Field(..., ge=-1.0, le=1.0, description="Raw model output score")
    normalized_score: float = Field(..., ge=0.0, le=1.0, description="Calibrated score between 0 and 1")
    threshold: float = Field(..., ge=0.0, le=1.0, description="Decision threshold applied")
    is_relevant: bool = Field(..., description="Boolean decision by this specific model")
    latency_ms: float = Field(default=0.0, description="Inference execution time in milliseconds")
    details: Dict[str, Any] = Field(default_factory=dict, description="Model-specific intermediate features")


class ValidationResult(BaseModel):
    """Comprehensive validation result output."""
    id: Optional[str] = Field(default=None, description="Identifier corresponding to the input QA pair")
    question: str = Field(..., description="Original input question")
    answer: str = Field(..., description="Original input answer")
    status: ValidationStatus = Field(..., description="Final categorical decision")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Ensemble confidence score [0.0 - 1.0]")
    reasoning: str = Field(..., description="Human-readable explanation of the validation outcome")
    model_scores: Dict[str, ModelScore] = Field(
        default_factory=dict,
        description="Individual scores from each model in the pipeline"
    )
    processing_time_ms: float = Field(default=0.0, description="Total pipeline latency in ms")


class BatchValidationRequest(BaseModel):
    """Request payload for batch QA validation."""
    pairs: List[QAPair] = Field(..., min_length=1, description="List of QA pairs to validate")
    validator_type: Optional[str] = Field(default="ensemble", description="Validator engine to use")


class BatchValidationResponse(BaseModel):
    """Response payload for batch QA validation."""
    total_processed: int
    relevant_count: int
    irrelevant_count: int
    uncertain_count: int
    results: List[ValidationResult]
    total_latency_ms: float
