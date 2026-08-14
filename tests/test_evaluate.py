"""Evaluation-helper tests: metrics, threshold sweep, and error collection."""

import numpy as np

from src.evaluate import collect_error_samples, compute_metrics, threshold_sweep


def test_perfect_predictions_score_one():
    y_true = [0, 0, 1, 1]
    probabilities = np.array([0.01, 0.10, 0.90, 0.99])
    metrics = compute_metrics(y_true, probabilities)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_latency_is_reported_per_review():
    metrics = compute_metrics([0, 1], np.array([0.2, 0.8]), latency_seconds=0.5)
    assert metrics["mean_latency_ms"] == 250.0


def test_threshold_sweep_covers_the_range():
    y_true = [0, 0, 1, 1]
    sweep = threshold_sweep(y_true, np.array([0.2, 0.4, 0.6, 0.8]))
    assert sweep["threshold"].is_monotonic_increasing
    assert set(sweep.columns) == {"threshold", "precision", "recall", "f1", "accuracy"}


def test_error_samples_surface_confident_mistakes():
    texts = ["right", "confidently wrong"]
    errors = collect_error_samples(texts, [1, 1], np.array([0.9, 0.02]))
    assert len(errors) == 1
    assert errors.loc[0, "review"] == "confidently wrong"
    assert errors.loc[0, "predicted_label"] == "Negative"
    assert errors.loc[0, "confidence"] > 0.9
