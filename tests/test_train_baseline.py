"""Baseline pipeline tests that run end-to-end on the tiny checked-in sample."""

from src.data import load_sample_data
from src.train_baseline import build_pipeline, top_features


def test_pipeline_trains_and_predicts_probabilities():
    splits = load_sample_data("data/sample_reviews.csv")
    model = build_pipeline()
    model.fit(splits["train"]["text"], splits["train"]["label"])
    probabilities = model.predict_proba(splits["test"]["text"])[:, 1]
    assert len(probabilities) == len(splits["test"])
    assert all(0.0 <= p <= 1.0 for p in probabilities)


def test_top_features_are_interpretable():
    splits = load_sample_data("data/sample_reviews.csv")
    model = build_pipeline()
    model.fit(splits["train"]["text"], splits["train"]["label"])
    features = top_features(model, k=5)
    assert len(features["most_positive"]) == 5
    assert len(features["most_negative"]) == 5
    assert features["most_positive"][0][1] > features["most_negative"][0][1]
