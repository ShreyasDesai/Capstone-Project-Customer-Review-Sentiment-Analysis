"""Train and evaluate the TF-IDF + Logistic Regression baseline."""

from __future__ import annotations

import argparse
import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR, REPORTS_DIR
from src.data import describe, load_imdb, load_sample_data
from src.evaluate import evaluate_probabilities, timed_predict


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(strip_accents="unicode", lowercase=True, ngram_range=(1, 2), min_df=2,
                                  max_df=0.95, sublinear_tf=True, max_features=80_000)),
        ("classifier", LogisticRegression(C=1.0, max_iter=2_000, class_weight="balanced", n_jobs=-1)),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=5_000, help="IMDb examples per split; omit with --full")
    parser.add_argument("--full", action="store_true", help="Train on all 25,000 IMDb training reviews")
    parser.add_argument("--smoke-test", action="store_true", help="Use the checked-in tiny data set only")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.smoke_test:
        splits = load_sample_data("data/sample_reviews.csv")
        source = "checked-in smoke-test sample (not IMDb)"
    else:
        splits = load_imdb(None if args.full else args.sample_size, args.seed)
        source = "stanfordnlp/imdb via Hugging Face Datasets"
    model = build_pipeline()
    model.fit(splits["train"]["text"], splits["train"]["label"])
    probabilities, elapsed = timed_predict(
        lambda texts: model.predict_proba(texts)[:, 1], splits["test"]["text"].tolist()
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = evaluate_probabilities(splits["test"]["label"], probabilities, REPORTS_DIR, "baseline", elapsed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "baseline_tfidf_logreg.joblib"
    joblib.dump(model, model_path)
    experiment = {"model": "TF-IDF (1-2 grams) + Logistic Regression", "data_source": source,
                  "dataset_summary": describe(splits).__dict__, "test_metrics": metrics, "artifact": str(model_path),
                  "warning": "Smoke-test metrics are not valid capstone results." if args.smoke_test else None}
    (REPORTS_DIR / "baseline_experiment.json").write_text(json.dumps(experiment, indent=2), encoding="utf-8")
    print(json.dumps(experiment, indent=2))


if __name__ == "__main__":
    main()
