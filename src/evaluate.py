"""Shared model evaluation and reporting helpers."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

from src.config import LABEL_NAMES


def evaluate_probabilities(y_true: pd.Series | np.ndarray, positive_probabilities: np.ndarray,
                           output_dir: Path, prefix: str, latency_seconds: float | None = None) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true)
    y_pred = (positive_probabilities >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    metrics = {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4), "precision": round(float(precision), 4),
               "recall": round(float(recall), 4), "f1": round(float(f1), 4),
               "roc_auc": round(float(roc_auc_score(y_true, positive_probabilities)), 4)}
    if latency_seconds is not None:
        metrics["mean_latency_ms"] = round(1000 * latency_seconds / max(1, len(y_true)), 2)
    (output_dir / f"metrics_{prefix}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=[LABEL_NAMES[0], LABEL_NAMES[1]], yticklabels=[LABEL_NAMES[0], LABEL_NAMES[1]], ax=axis)
    axis.set(xlabel="Predicted sentiment", ylabel="True sentiment", title=f"{prefix} confusion matrix")
    figure.tight_layout()
    figure.savefig(output_dir / f"confusion_matrix_{prefix}.png", dpi=160)
    plt.close(figure)
    return metrics


def timed_predict(predict_function: Any, texts: list[str]) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    values = predict_function(texts)
    return np.asarray(values), time.perf_counter() - start
