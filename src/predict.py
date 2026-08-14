"""Model loading and prediction helpers shared by the Streamlit app and the API."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.config import DECISION_THRESHOLD, LABEL_NAMES, LOW_CONFIDENCE_BAND


def load_baseline(path: Path) -> Any:
    """Load the persisted TF-IDF + Logistic Regression pipeline."""
    import joblib

    if not path.exists():
        raise FileNotFoundError(
            f"No baseline artifact at {path}. Run `python -m src.train_baseline` first."
        )
    return joblib.load(path)


def positive_probabilities(model: Any, reviews: Sequence[str]) -> np.ndarray:
    """Positive-class probabilities for a batch, tolerant of list-returning models."""
    return np.asarray(model.predict_proba(list(reviews)), dtype=float)[:, 1]


def describe_prediction(probability: float, threshold: float = DECISION_THRESHOLD) -> dict:
    """Turn one probability into the response contract used everywhere in the project."""
    label = int(probability >= threshold)
    low, high = LOW_CONFIDENCE_BAND
    return {
        "label": label,
        "sentiment": LABEL_NAMES[label],
        "positive_probability": float(probability),
        "negative_probability": float(1 - probability),
        "confidence": float(max(probability, 1 - probability)),
        "needs_human_review": bool(low <= probability <= high),
        "threshold_used": threshold,
    }


def predict_baseline(model: Any, review: str, threshold: float = DECISION_THRESHOLD) -> dict:
    """Score a single review. Raises on blank input rather than guessing."""
    if not review or not review.strip():
        raise ValueError("Enter a non-empty review.")
    return describe_prediction(float(positive_probabilities(model, [review])[0]), threshold)


def predict_batch(model: Any, reviews: Sequence[str],
                  threshold: float = DECISION_THRESHOLD) -> list[dict]:
    """Score many reviews in one vectorised call."""
    if any(not str(review).strip() for review in reviews):
        raise ValueError("Enter a non-empty review.")
    return [describe_prediction(float(p), threshold)
            for p in positive_probabilities(model, list(reviews))]
