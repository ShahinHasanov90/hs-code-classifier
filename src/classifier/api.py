"""
FastAPI application for the HS Code Classifier.

Endpoints:
  - POST /classify        : Classify a single goods description
  - POST /classify/batch  : Classify multiple descriptions
  - POST /suggest         : Get top-K candidate codes
  - GET  /health          : Health check
"""

import logging
import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from classifier.model import HSClassifier
from classifier.schemas import (
    BatchClassifyRequest,
    BatchClassifyResponse,
    ClassifyRequest,
    ClassifyResponse,
    CodePrediction,
    ErrorResponse,
    HealthResponse,
    SuggestCandidate,
    SuggestRequest,
    SuggestResponse,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="HS Code Classifier API",
    description=(
        "ML-powered Harmonized System (HS) code classification from goods descriptions. "
        "Supports hierarchical prediction at chapter (2-digit), heading (4-digit), "
        "and subheading (6-digit) levels."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model reference
_classifier: Optional[HSClassifier] = None


def get_classifier() -> HSClassifier:
    """Get the loaded classifier instance."""
    global _classifier
    if _classifier is None:
        model_path = os.environ.get("MODEL_PATH", "models/hs_classifier.pkl")
        if os.path.exists(model_path):
            logger.info(f"Loading model from {model_path}")
            _classifier = HSClassifier.load(model_path)
        else:
            raise HTTPException(
                status_code=503,
                detail=f"Model not found at {model_path}. Train a model first.",
            )
    return _classifier


def set_classifier(classifier: HSClassifier) -> None:
    """Set the classifier instance (useful for testing)."""
    global _classifier
    _classifier = classifier


@app.post(
    "/classify",
    response_model=ClassifyResponse,
    responses={503: {"model": ErrorResponse}},
    summary="Classify a goods description",
    tags=["Classification"],
)
async def classify(request: ClassifyRequest) -> ClassifyResponse:
    """
    Classify a single goods description and return HS codes at all three levels.
    """
    classifier = get_classifier()
    try:
        result = classifier.predict(request.description, language=request.language)
        return ClassifyResponse(
            chapter=CodePrediction(**result["chapter"]),
            heading=CodePrediction(**result["heading"]),
            subheading=CodePrediction(**result["subheading"]),
        )
    except Exception as e:
        logger.error(f"Classification error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/classify/batch",
    response_model=BatchClassifyResponse,
    responses={503: {"model": ErrorResponse}},
    summary="Classify multiple goods descriptions",
    tags=["Classification"],
)
async def classify_batch(request: BatchClassifyRequest) -> BatchClassifyResponse:
    """
    Classify multiple goods descriptions in a single request.
    Maximum 1000 items per batch.
    """
    classifier = get_classifier()
    results = []
    try:
        for item in request.items:
            result = classifier.predict(item.description, language=item.language)
            results.append(
                ClassifyResponse(
                    chapter=CodePrediction(**result["chapter"]),
                    heading=CodePrediction(**result["heading"]),
                    subheading=CodePrediction(**result["subheading"]),
                )
            )
        return BatchClassifyResponse(results=results, total=len(results))
    except Exception as e:
        logger.error(f"Batch classification error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/suggest",
    response_model=SuggestResponse,
    responses={503: {"model": ErrorResponse}},
    summary="Get top-K candidate HS codes",
    tags=["Classification"],
)
async def suggest(request: SuggestRequest) -> SuggestResponse:
    """
    Return the top-K most likely subheading codes with confidence scores
    for a goods description.
    """
    classifier = get_classifier()
    try:
        candidates = classifier.suggest(
            request.description,
            top_k=request.top_k,
            language=request.language,
        )
        return SuggestResponse(
            candidates=[SuggestCandidate(**c) for c in candidates],
            query=request.description,
        )
    except Exception as e:
        logger.error(f"Suggestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["System"],
)
async def health() -> HealthResponse:
    """Check the service health and model status."""
    global _classifier
    return HealthResponse(
        status="healthy",
        model_loaded=_classifier is not None and _classifier.is_trained,
        version="1.0.0",
    )
