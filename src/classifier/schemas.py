"""
Pydantic schemas for the HS Code Classifier API.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


# --- Request Schemas ---

class ClassifyRequest(BaseModel):
    """Request body for single classification."""
    description: str = Field(..., min_length=1, description="Goods description to classify")
    language: Optional[str] = Field(
        default="en",
        description="Language code: 'en', 'ru', or 'az'",
        pattern="^(en|ru|az)$",
    )


class BatchItem(BaseModel):
    """Single item in a batch classification request."""
    description: str = Field(..., min_length=1, description="Goods description to classify")
    language: Optional[str] = Field(
        default="en",
        description="Language code: 'en', 'ru', or 'az'",
        pattern="^(en|ru|az)$",
    )


class BatchClassifyRequest(BaseModel):
    """Request body for batch classification."""
    items: List[BatchItem] = Field(..., min_length=1, max_length=1000, description="List of items to classify")


class SuggestRequest(BaseModel):
    """Request body for top-K suggestions."""
    description: str = Field(..., min_length=1, description="Goods description")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of candidates to return")
    language: Optional[str] = Field(
        default="en",
        description="Language code: 'en', 'ru', or 'az'",
        pattern="^(en|ru|az)$",
    )


# --- Response Schemas ---

class CodePrediction(BaseModel):
    """A single HS code prediction with confidence."""
    code: str = Field(..., description="HS code")
    description: Optional[str] = Field(None, description="Code description")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")


class ClassifyResponse(BaseModel):
    """Response for single classification."""
    chapter: CodePrediction = Field(..., description="Chapter-level prediction (2-digit)")
    heading: CodePrediction = Field(..., description="Heading-level prediction (4-digit)")
    subheading: CodePrediction = Field(..., description="Subheading-level prediction (6-digit)")


class BatchClassifyResponse(BaseModel):
    """Response for batch classification."""
    results: List[ClassifyResponse] = Field(..., description="Classification results")
    total: int = Field(..., description="Total number of classified items")


class SuggestCandidate(BaseModel):
    """A candidate HS code suggestion."""
    code: str = Field(..., description="HS subheading code")
    description: Optional[str] = Field(None, description="Code description")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")


class SuggestResponse(BaseModel):
    """Response for top-K suggestions."""
    candidates: List[SuggestCandidate] = Field(..., description="Ranked candidate codes")
    query: str = Field(..., description="Original query description")


class HealthResponse(BaseModel):
    """Response for health check."""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether the model is loaded")
    version: str = Field(..., description="API version")


class ErrorResponse(BaseModel):
    """Error response."""
    detail: str = Field(..., description="Error message")
