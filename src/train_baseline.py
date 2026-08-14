"""Train and evaluate the TF-IDF + Logistic Regression baseline.

Examples
--------
python -m src.train_baseline --sample-size 5000
python -m src.train_baseline --full
python -m src.train_baseline --offline-csv data/external/imdb_50k.csv --full
python -m src.train_baseline --smoke-test
"""

from __future__ import annotations

import argparse
import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import (
    BASELINE_MODEL_PATH,
    DEFAULT_SAMPLE_SIZE,
    LOGREG_C,
    LOGREG_MAX_ITER,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    TFIDF_MAX_DF,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
)
from src.data import describe, load_imdb, load_imdb_csv, load_sample_data
from src.evaluate import evaluate_probabilities, log_experiment, timed_predict


def build_pipeline() -> Pipeline:
    """TF-IDF word n-grams into a balanced logistic regression.

    Logistic regression is deliberate: coefficients map back to n-grams, so the
    baseline is inspectable and gives the transformer something honest to beat.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            strip_accents="unicode", lowercase=True, ngram_range=TFIDF_NGRAM_RANGE,
            min_df=TFIDF_MIN_DF, max_df=TFIDF_MAX_DF, sublinear_tf=True,
            max_features=TFIDF_MAX_FEATURES,
        )),
        ("classifier", LogisticRegression(
            C=LOGREG_C, max_iter=LOGREG_MAX_ITER, class_weight="balanced",
        )),
    ])


def top_features(model: Pipeline, k: int = 20) -> dict[str, list[list]]:
    """Most positive and most negative n-grams - the baseline's interpretability story."""
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    names = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0]
    order = weights.argsort()
    return {
        "most_positive": [[str(names[i]), round(float(weights[i]), 4)] for i in order[-k:][::-1]],
        "most_negative": [[str(names[i]), round(float(weights[i]), 4)] for i in order[:k]],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE,
                        help="IMDb examples per split; ignored with --full")
    parser.add_argument("--full", action="store_true", help="Use the complete labelled corpus")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Use the tiny checked-in sample only; metrics are NOT capstone results")
    parser.add_argument("--offline-csv", type=str, default=None,
                        help="Path to the local IMDb 50k CSV; use when the Hugging Face Hub is unreachable")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample_size = None if args.full else args.sample_size

    if args.smoke_test:
        splits = load_sample_data("data/sample_reviews.csv")
    elif args.offline_csv:
        splits = load_imdb_csv(args.offline_csv, sample_size, args.seed)
    else:
        splits = load_imdb(sample_size, args.seed)

    summary = describe(splits)
    model = build_pipeline()
    model.fit(splits["train"]["text"], splits["train"]["label"])

    probabilities, elapsed = timed_predict(
        lambda texts: model.predict_proba(texts)[:, 1], splits["test"]["text"].tolist()
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = evaluate_probabilities(
        splits["test"]["label"], probabilities, REPORTS_DIR, "baseline",
        latency_seconds=elapsed, texts=splits["test"]["text"].tolist(),
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, BASELINE_MODEL_PATH)

    experiment = {
        "model": "TF-IDF (1-2 grams) + Logistic Regression",
        "model_family": "baseline",
        "data_source": summary.source,
        "dataset_summary": summary.as_dict(),
        "hyperparameters": {
            "ngram_range": list(TFIDF_NGRAM_RANGE), "min_df": TFIDF_MIN_DF,
            "max_df": TFIDF_MAX_DF, "max_features": TFIDF_MAX_FEATURES,
            "C": LOGREG_C, "class_weight": "balanced", "seed": args.seed,
        },
        "test_metrics": {k: v for k, v in metrics.items()
                         if k not in {"per_class", "confusion_matrix"}},
        "confusion_matrix": metrics["confusion_matrix"],
        "top_features": top_features(model),
        "artifact": str(BASELINE_MODEL_PATH.relative_to(BASELINE_MODEL_PATH.parents[1])),
        "warning": "Smoke-test metrics are not valid capstone results." if args.smoke_test else None,
    }
    (REPORTS_DIR / "baseline_experiment.json").write_text(
        json.dumps(experiment, indent=2), encoding="utf-8"
    )
    log_experiment({"stage": "train", **{k: experiment[k] for k in
                                         ("model", "data_source", "hyperparameters", "test_metrics")}})
    print(json.dumps(experiment["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
