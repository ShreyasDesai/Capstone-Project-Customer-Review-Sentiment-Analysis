"""FastAPI contract tests using an in-process TestClient (no server required)."""

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_model


class _StubBaseline:
    def predict_proba(self, texts):
        return [[0.12, 0.88] if "good" in t.lower() else [0.93, 0.07] for t in texts]


@pytest.fixture(autouse=True)
def stub_model():
    get_model.cache_clear()
    app.dependency_overrides = {}
    original = get_model.__wrapped__
    get_model.__dict__.setdefault("_original", original)
    import api.main as module

    module.get_model = lambda: {"kind": "baseline", "name": "stub", "model": _StubBaseline()}
    yield
    module.get_model = get_model


@pytest.fixture
def client():
    return TestClient(app)


def test_health_reports_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info_exposes_threshold_and_disclaimer(client):
    body = client.get("/model-info").json()
    assert body["decision_threshold"] == 0.5
    assert "human" in body["disclaimer"].lower()


def test_predict_returns_full_contract(client):
    body = client.post("/predict", json={"text": "a really good film"}).json()
    assert body["sentiment"] == "Positive"
    assert body["label"] == 1
    assert body["positive_probability"] == pytest.approx(0.88)
    assert body["negative_probability"] == pytest.approx(0.12)
    assert body["needs_human_review"] is False
    assert body["disclaimer"]


def test_negative_review_is_classified_negative(client):
    body = client.post("/predict", json={"text": "dull and badly paced"}).json()
    assert body["sentiment"] == "Negative"


def test_batch_endpoint_scores_every_review(client):
    body = client.post("/predict/batch",
                       json={"texts": ["a good one", "an awful one"]}).json()
    assert [item["sentiment"] for item in body] == ["Positive", "Negative"]


def test_blank_review_is_rejected(client):
    assert client.post("/predict", json={"text": ""}).status_code == 422
