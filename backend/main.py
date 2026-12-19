"""FastAPI REST API serving the trained PhishGuard phishing detector.

Privacy guarantee: email subjects, bodies, and senders are processed strictly
in memory and are never logged, cached, or persisted to disk.

Run locally:
    uvicorn backend.main:app --port 8000
    (On Windows systems that block wrapper exes: python -m uvicorn backend.main:app --port 8000)
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import HealthResponse, PredictRequest, PredictResponse
from ml.config import MODEL_VERSION
from ml.predict import format_email_text, load_model, predict
from ml.preprocess import clean_text

logger = logging.getLogger(__name__)

# Permit only Chrome extension origins and local loopback hosts.
_ALLOWED_ORIGIN_REGEX = (
    r"^(chrome-extension://[a-z]{32}|https?://(localhost|127\.0\.0\.1)(:\d+)?)$"
)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Load and warm up the trained model once during application startup."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    load_model()
    logger.info("PhishGuard API ready (model_version=%s).", MODEL_VERSION)
    yield


app = FastAPI(
    title="PhishGuard API",
    description="Local REST API for phishing email detection using TF-IDF + Multinomial Naive Bayes.",
    version=MODEL_VERSION,
    contact={"name": "Satish Kohale"},
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=_ALLOWED_ORIGIN_REGEX,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    """Liveness endpoint checked by the Chrome extension popup status light."""
    return HealthResponse(status="ok")


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
async def predict_email(payload: PredictRequest) -> PredictResponse:
    """Classify an email as ``phishing`` or ``safe`` with top suspicious terms.

    Never logs or stores email content. Rejects inputs that become empty after
    shared ``clean_text()`` preprocessing (e.g., punctuation-only or script tags).
    """
    combined = format_email_text(payload.subject, payload.body)
    if not clean_text(combined):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Email contains no analyzable text after preprocessing.",
        )

    start = time.perf_counter()
    result = predict(subject=payload.subject, body=payload.body)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    # Log only timing and class outcome — never email subject, body, or sender.
    logger.info("Prediction completed in %.2f ms (label=%s).", elapsed_ms, result["label"])

    return PredictResponse(
        label=result["label"],
        phishing_probability=result["phishing_probability"],
        top_terms=result["top_terms"],
        model_version=MODEL_VERSION,
    )
