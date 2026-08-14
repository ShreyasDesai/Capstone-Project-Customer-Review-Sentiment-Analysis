"""Prediction-helper tests covering the contract the UI and API both depend on."""

import numpy as np
import pytest

from src.predict import describe_prediction, predict_baseline, predict_batch


class StubModel:
    """Returns a fixed positive probability; shape mirrors scikit-learn's output."""

    def __init__(self, probability: float = 0.8):
        self.probability = probability

    def predict_proba(self, values):
        return np.array([[1 - self.probability, self.probability] for _ in values])


def test_prediction_has_user_facing_fields():
    prediction = predict_baseline(StubModel(), "A useful review")
    assert prediction["sentiment"] == "Positive"
    assert prediction["label"] == 1
    assert prediction["confidence"] == pytest.approx(0.8)
    assert prediction["negative_probability"] == pytest.approx(0.2)


def test_empty_review_is_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        predict_baseline(StubModel(), "   ")


def test_negative_side_of_the_threshold():
    prediction = predict_baseline(StubModel(0.1), "Dull and slow")
    assert prediction["sentiment"] == "Negative"
    assert prediction["label"] == 0


def test_uncertain_predictions_are_flagged_for_human_review():
    assert describe_prediction(0.51)["needs_human_review"] is True
    assert describe_prediction(0.95)["needs_human_review"] is False


def test_batch_prediction_scores_every_review():
    results = predict_batch(StubModel(), ["one", "two", "three"])
    assert len(results) == 3
    assert all(r["sentiment"] == "Positive" for r in results)


def test_batch_rejects_blank_entries():
    with pytest.raises(ValueError, match="non-empty"):
        predict_batch(StubModel(), ["fine", "  "])
