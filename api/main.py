"""FastAPI scoring service for customer-review sentiment.

Run locally:
    uvicorn api.main:app --reload --port 8000
Then open http://127.0.0.1:8000/docs

The service loads whichever trained artefact exists. The fine-tuned DistilBERT is
preferred when `models/distilbert_imdb/` is present; otherwise it falls back to the
TF-IDF + Logistic Regression baseline. Nothing is ever trained at request time.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import (
    BASELINE_MODEL_PATH,
    DECISION_THRESHOLD,
    LABEL_NAMES,
    LOW_CONFIDENCE_BAND,
    RESPONSIBLE_USE_DISCLAIMER,
    TRANSFORMER_MODEL_DIR,
)

app = FastAPI(
    title="Customer Review Sentiment Analysis API",
    description=(
        "Binary sentiment classification for customer reviews. "
        "Returns a label, a calibrated-probability score, and a human-review flag. "
        + RESPONSIBLE_USE_DISCLAIMER
    ),
    version="1.1.0",
)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class ReviewRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20_000,
                      examples=["An absorbing film with a terrific cast and a warm ending."])


class BatchReviewRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=256)


class SentimentResponse(BaseModel):
    sentiment: Literal["Negative", "Positive"]
    label: int
    positive_probability: float
    negative_probability: float
    confidence: float
    needs_human_review: bool
    threshold_used: float
    model: str
    disclaimer: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model: str


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def get_model() -> dict[str, Any]:
    """Load the best available artefact exactly once per process."""
    if TRANSFORMER_MODEL_DIR.exists() and any(TRANSFORMER_MODEL_DIR.iterdir()):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(TRANSFORMER_MODEL_DIR))
            model = AutoModelForSequenceClassification.from_pretrained(str(TRANSFORMER_MODEL_DIR))
            model.eval()
            return {"kind": "transformer", "name": "DistilBERT (fine-tuned)",
                    "model": model, "tokenizer": tokenizer, "torch": torch}
        except Exception:  # pragma: no cover - fall back rather than fail the service
            pass

    if BASELINE_MODEL_PATH.exists():
        import joblib

        return {"kind": "baseline", "name": "TF-IDF + Logistic Regression",
                "model": joblib.load(BASELINE_MODEL_PATH)}

    return {"kind": "none", "name": "none"}


def _score(bundle: dict[str, Any], texts: list[str]) -> list[float]:
    if bundle["kind"] == "baseline":
        import numpy as np

        return [float(p) for p in np.asarray(
            bundle["model"].predict_proba(texts), dtype=float)[:, 1]]
    torch = bundle["torch"]
    encoded = bundle["tokenizer"](texts, truncation=True, max_length=256,
                                  padding=True, return_tensors="pt")
    with torch.no_grad():
        logits = bundle["model"](**encoded).logits
    return [float(p) for p in torch.softmax(logits, dim=1)[:, 1]]


def _respond(probability: float, model_name: str) -> SentimentResponse:
    label = int(probability >= DECISION_THRESHOLD)
    confidence = max(probability, 1 - probability)
    low, high = LOW_CONFIDENCE_BAND
    return SentimentResponse(
        sentiment=LABEL_NAMES[label], label=label,
        positive_probability=round(probability, 4),
        negative_probability=round(1 - probability, 4),
        confidence=round(confidence, 4),
        needs_human_review=bool(low <= probability <= high),
        threshold_used=DECISION_THRESHOLD, model=model_name,
        disclaimer=RESPONSIBLE_USE_DISCLAIMER,
    )


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    bundle = get_model()
    return HealthResponse(status="ok", model_loaded=bundle["kind"] != "none",
                          model=bundle["name"])


@app.get("/model-info", tags=["ops"])
def model_info() -> dict[str, Any]:
    bundle = get_model()
    return {
        "model": bundle["name"], "kind": bundle["kind"],
        "labels": LABEL_NAMES, "decision_threshold": DECISION_THRESHOLD,
        "human_review_band": list(LOW_CONFIDENCE_BAND),
        "disclaimer": RESPONSIBLE_USE_DISCLAIMER,
    }


@app.post("/predict", response_model=SentimentResponse, tags=["inference"])
def predict(request: ReviewRequest) -> SentimentResponse:
    bundle = get_model()
    if bundle["kind"] == "none":
        raise HTTPException(status_code=503,
                            detail="No trained artefact found. Run `python -m src.train_baseline` first.")
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Review text must not be blank.")
    return _respond(_score(bundle, [request.text])[0], bundle["name"])


@app.post("/predict/batch", response_model=list[SentimentResponse], tags=["inference"])
def predict_batch(request: BatchReviewRequest) -> list[SentimentResponse]:
    bundle = get_model()
    if bundle["kind"] == "none":
        raise HTTPException(status_code=503,
                            detail="No trained artefact found. Run `python -m src.train_baseline` first.")
    if any(not text.strip() for text in request.texts):
        raise HTTPException(status_code=422, detail="Review text must not be blank.")
    return [_respond(p, bundle["name"]) for p in _score(bundle, request.texts)]
