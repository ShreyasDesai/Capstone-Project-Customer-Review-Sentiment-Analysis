"""Shared model evaluation, figure generation, and experiment logging helpers."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe: notebooks, CI, and Docker all use this path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from src.config import DECISION_THRESHOLD, EXPERIMENT_LOG_PATH, FIGURES_DIR, LABEL_NAMES

sns.set_theme(style="whitegrid")


# --------------------------------------------------------------------------- #
# Core metric computation
# --------------------------------------------------------------------------- #
def compute_metrics(
    y_true: Sequence[int] | np.ndarray,
    positive_probabilities: np.ndarray,
    threshold: float = DECISION_THRESHOLD,
    latency_seconds: float | None = None,
) -> dict[str, float]:
    """Return the full metric set used across the capstone, at one threshold."""
    y_true = np.asarray(y_true)
    y_pred = (positive_probabilities >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    metrics: dict[str, float] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc_score(y_true, positive_probabilities)), 4),
        "pr_auc": round(float(average_precision_score(y_true, positive_probabilities)), 4),
        "threshold": threshold,
        "n_test": int(len(y_true)),
    }
    if latency_seconds is not None:
        metrics["mean_latency_ms"] = round(1000 * latency_seconds / max(1, len(y_true)), 2)
        metrics["total_inference_seconds"] = round(float(latency_seconds), 3)
    return metrics


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(y_true, y_pred, prefix: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=[LABEL_NAMES[0], LABEL_NAMES[1]],
        yticklabels=[LABEL_NAMES[0], LABEL_NAMES[1]], ax=axis,
    )
    axis.set(xlabel="Predicted sentiment", ylabel="True sentiment",
             title=f"Confusion matrix - {prefix}")
    figure.tight_layout()
    path = output_dir / f"confusion_matrix_{prefix}.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def plot_roc_curve(y_true, probabilities, prefix: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    auc = roc_auc_score(y_true, probabilities)
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.plot(fpr, tpr, label=f"{prefix} (AUC = {auc:.4f})", linewidth=2)
    axis.plot([0, 1], [0, 1], "--", color="grey", linewidth=1, label="Random")
    axis.set(xlabel="False positive rate", ylabel="True positive rate",
             title=f"ROC curve - {prefix}")
    axis.legend(loc="lower right")
    figure.tight_layout()
    path = output_dir / f"roc_curve_{prefix}.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def plot_precision_recall_curve(y_true, probabilities, prefix: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    ap = average_precision_score(y_true, probabilities)
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.plot(recall, precision, linewidth=2, label=f"{prefix} (PR-AUC = {ap:.4f})")
    axis.set(xlabel="Recall", ylabel="Precision", title=f"Precision-recall curve - {prefix}")
    axis.legend(loc="lower left")
    figure.tight_layout()
    path = output_dir / f"pr_curve_{prefix}.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def plot_confidence_distribution(probabilities, y_true, prefix: str, output_dir: Path) -> Path:
    """Where the model is confident and where it sits on the fence."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({
        "probability": np.asarray(probabilities),
        "true": [LABEL_NAMES[int(v)] for v in np.asarray(y_true)],
    })
    figure, axis = plt.subplots(figsize=(6, 4))
    sns.histplot(data=frame, x="probability", hue="true", bins=40, element="step",
                 stat="count", common_norm=False, ax=axis)
    axis.axvline(0.5, color="black", linestyle="--", linewidth=1)
    axis.set(xlabel="Predicted probability of positive sentiment", ylabel="Reviews",
             title=f"Confidence distribution - {prefix}")
    figure.tight_layout()
    path = output_dir / f"confidence_distribution_{prefix}.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def plot_model_comparison(metrics_by_model: dict[str, dict[str, float]], output_dir: Path) -> Path:
    """Grouped bar chart comparing every trained model on the shared metric set."""
    output_dir.mkdir(parents=True, exist_ok=True)
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    rows = [
        {"model": name, "metric": key, "value": values[key]}
        for name, values in metrics_by_model.items()
        for key in keys
        if key in values
    ]
    frame = pd.DataFrame(rows)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=frame, x="metric", y="value", hue="model", ax=axis)
    axis.set(ylim=(0, 1.05), xlabel="", ylabel="Score", title="Model comparison on the held-out test split")
    for container in axis.containers:
        axis.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    axis.legend(title="")
    figure.tight_layout()
    path = output_dir / "model_comparison.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


# --------------------------------------------------------------------------- #
# Threshold analysis and error analysis
# --------------------------------------------------------------------------- #
def threshold_sweep(y_true, probabilities, steps: int = 19) -> pd.DataFrame:
    """F1/precision/recall across candidate thresholds, for threshold selection."""
    y_true = np.asarray(y_true)
    rows = []
    for threshold in np.linspace(0.05, 0.95, steps):
        y_pred = (probabilities >= threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
        rows.append({
            "threshold": round(float(threshold), 3),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        })
    return pd.DataFrame(rows)


def collect_error_samples(
    texts: Sequence[str], y_true, probabilities, top_n: int = 10, char_limit: int = 400
) -> pd.DataFrame:
    """The most confidently wrong predictions - the honest failure-case evidence."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    y_pred = (probabilities >= DECISION_THRESHOLD).astype(int)
    confidence = np.where(y_pred == 1, probabilities, 1 - probabilities)
    frame = pd.DataFrame({
        "review": [str(t)[:char_limit] for t in texts],
        "true_label": [LABEL_NAMES[int(v)] for v in y_true],
        "predicted_label": [LABEL_NAMES[int(v)] for v in y_pred],
        "positive_probability": np.round(probabilities, 4),
        "confidence": np.round(confidence, 4),
    })
    errors = frame[frame["true_label"] != frame["predicted_label"]]
    return errors.sort_values("confidence", ascending=False).head(top_n).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def evaluate_probabilities(
    y_true,
    positive_probabilities: np.ndarray,
    output_dir: Path,
    prefix: str,
    latency_seconds: float | None = None,
    texts: Sequence[str] | None = None,
    threshold: float = DECISION_THRESHOLD,
) -> dict[str, float]:
    """Score a model, write metrics JSON, and render every evaluation figure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true)
    positive_probabilities = np.asarray(positive_probabilities, dtype=float)
    y_pred = (positive_probabilities >= threshold).astype(int)

    metrics = compute_metrics(y_true, positive_probabilities, threshold, latency_seconds)
    metrics["per_class"] = classification_report(
        y_true, y_pred, target_names=[LABEL_NAMES[0], LABEL_NAMES[1]],
        output_dict=True, zero_division=0,
    )
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    (output_dir / f"metrics_{prefix}.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    plot_confusion_matrix(y_true, y_pred, prefix, FIGURES_DIR)
    plot_roc_curve(y_true, positive_probabilities, prefix, FIGURES_DIR)
    plot_precision_recall_curve(y_true, positive_probabilities, prefix, FIGURES_DIR)
    plot_confidence_distribution(positive_probabilities, y_true, prefix, FIGURES_DIR)

    sweep = threshold_sweep(y_true, positive_probabilities)
    sweep.to_csv(output_dir / f"threshold_sweep_{prefix}.csv", index=False)

    if texts is not None:
        errors = collect_error_samples(texts, y_true, positive_probabilities)
        errors.to_csv(output_dir / f"error_samples_{prefix}.csv", index=False)

    return metrics


def timed_predict(predict_function: Callable[[list[str]], Any], texts: list[str]):
    """Run a prediction function and return (values, wall-clock seconds)."""
    start = time.perf_counter()
    values = predict_function(texts)
    return np.asarray(values), time.perf_counter() - start


def log_experiment(record: dict[str, Any], path: Path = EXPERIMENT_LOG_PATH) -> None:
    """Append one JSON line per training run so experiments stay comparable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")
