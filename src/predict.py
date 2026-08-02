"""Model loading and single-review prediction helpers for the Streamlit app."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from src.config import LABEL_NAMES


def load_baseline(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"No baseline artifact at {path}. Run src/train_baseline.py first.")
    return joblib.load(path)


def predict_baseline(model: Any, review: str) -> dict[str, float | int | str]:
    if not review or not review.strip():
        raise ValueError("Enter a non-empty review.")
    probability = float(model.predict_proba([review])[0, 1])
    label = int(probability >= 0.5)
    return {"label": label, "sentiment": LABEL_NAMES[label], "positive_probability": probability,
            "negative_probability": 1 - probability, "confidence": max(probability, 1 - probability)}
