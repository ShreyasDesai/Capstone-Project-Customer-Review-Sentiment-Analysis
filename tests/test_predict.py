import pytest

from src.predict import predict_baseline


class StubModel:
    def predict_proba(self, values):
        assert len(values) == 1
        return [[0.2, 0.8]]


def test_prediction_has_user_facing_fields():
    prediction = predict_baseline(StubModel(), "A useful review")
    assert prediction["sentiment"] == "Positive"
    assert prediction["confidence"] == pytest.approx(0.8)


def test_empty_review_is_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        predict_baseline(StubModel(), "   ")
