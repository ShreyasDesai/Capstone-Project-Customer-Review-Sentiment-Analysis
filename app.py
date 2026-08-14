"""Streamlit deployment prototype for customer-review sentiment analysis.

Run with:
    streamlit run app.py

The app never trains. It loads the artefact produced by `src.train_baseline`
(or `src.train_transformer`) and presents the prediction, the confidence, the
human-review flag, and the recorded evaluation evidence.
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import (
    BASELINE_MODEL_PATH,
    FIGURES_DIR,
    LOW_CONFIDENCE_BAND,
    REPORTS_DIR,
    RESPONSIBLE_USE_DISCLAIMER,
)
from src.predict import load_baseline, predict_baseline, predict_batch

st.set_page_config(page_title="Review Sentiment Analysis", page_icon="📝", layout="wide")


@st.cache_resource
def get_model():
    return load_baseline(BASELINE_MODEL_PATH)


@st.cache_data
def get_metrics() -> dict | None:
    path = REPORTS_DIR / "metrics_baseline.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


st.title("Customer Review Sentiment Analysis")
st.caption(
    "TF-IDF + Logistic Regression baseline trained on the IMDb Large Movie Review "
    "Dataset through the reproducible pipeline in `src/`."
)

metrics = get_metrics()

with st.sidebar:
    st.header("Model information")
    st.write("**Deployed model:** TF-IDF (1–2 grams) + Logistic Regression")
    st.write("**Labels:** 0 = Negative, 1 = Positive")
    st.write(f"**Human-review band:** {LOW_CONFIDENCE_BAND[0]:.2f} – {LOW_CONFIDENCE_BAND[1]:.2f}")
    if metrics:
        st.divider()
        st.subheader("Held-out test metrics")
        st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        st.metric("F1 (positive)", f"{metrics['f1']:.4f}")
        st.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        st.caption(f"Evaluated on {metrics['n_test']:,} held-out reviews.")
    st.divider()
    st.info(
        "For the transformer version, run `python -m src.train_transformer` and "
        "restart the app — it picks up the newer artefact automatically."
    )

try:
    model = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.code("python -m src.train_baseline --sample-size 5000", language="bash")
    st.stop()

single, batch, evidence = st.tabs(["Single review", "Batch scoring", "Evaluation evidence"])

# --------------------------------------------------------------------------- #
with single:
    review = st.text_area(
        "Paste a customer or movie review",
        value="The story started slowly, but the performances were excellent and the ending was satisfying.",
        height=160,
    )
    if st.button("Analyse sentiment", type="primary"):
        result = predict_baseline(model, review)
        left, middle, right = st.columns(3)
        left.metric("Sentiment", result["sentiment"])
        middle.metric("Confidence", f"{result['confidence']:.1%}")
        right.metric("Positive probability", f"{result['positive_probability']:.1%}")
        st.progress(float(result["positive_probability"]),
                    text="Probability of positive sentiment")
        if result["needs_human_review"]:
            st.warning(
                "Low confidence — this review sits close to the decision boundary and "
                "should be routed to a human reviewer."
            )

    st.subheader("Worked examples")
    samples = pd.DataFrame([
        {"Review": "An absorbing film with a terrific cast and a warm ending.",
         "Expected": "Positive"},
        {"Review": "The plot is confusing, the pacing drags, and the dialogue feels wooden.",
         "Expected": "Negative"},
        {"Review": "It has some memorable scenes, although the middle act loses momentum.",
         "Expected": "Mixed / uncertain"},
        {"Review": "Wonderful — another three hours of nothing happening.",
         "Expected": "Negative (sarcasm — known failure case)"},
    ])
    scored = predict_batch(model, samples["Review"].tolist())
    samples["Model output"] = [item["sentiment"] for item in scored]
    samples["Confidence"] = [f"{item['confidence']:.1%}" for item in scored]
    st.dataframe(samples, hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------- #
with batch:
    st.write("Paste one review per line, or upload a CSV with a `text` column.")
    uploaded = st.file_uploader("CSV file", type="csv")
    pasted = st.text_area("Or paste reviews (one per line)", height=140,
                          placeholder="Great service, arrived early.\nBroken on arrival and support never replied.")
    reviews: list[str] = []
    if uploaded is not None:
        frame = pd.read_csv(uploaded)
        column = "text" if "text" in frame.columns else frame.columns[0]
        reviews = frame[column].astype(str).tolist()
    elif pasted.strip():
        reviews = [line for line in pasted.splitlines() if line.strip()]

    if reviews and st.button("Score batch", type="primary"):
        results = pd.DataFrame(predict_batch(model, reviews))
        results.insert(0, "review", reviews)
        results["positive_probability"] = results["positive_probability"].round(4)
        results["confidence"] = results["confidence"].round(4)
        st.dataframe(
            results[["review", "sentiment", "confidence", "positive_probability",
                     "needs_human_review"]],
            hide_index=True, use_container_width=True,
        )
        flagged = int(results["needs_human_review"].sum())
        st.caption(f"{flagged} of {len(results)} reviews fall in the human-review band.")
        st.download_button("Download results as CSV",
                           results.to_csv(index=False).encode("utf-8"),
                           file_name="sentiment_predictions.csv", mime="text/csv")

# --------------------------------------------------------------------------- #
with evidence:
    if metrics:
        st.subheader("Recorded held-out test metrics")
        headline = {k: v for k, v in metrics.items()
                    if k not in {"per_class", "confusion_matrix"}}
        st.dataframe(pd.DataFrame([headline]), hide_index=True, use_container_width=True)
    figures = [
        ("confusion_matrix_baseline.png", "Confusion matrix"),
        ("roc_curve_baseline.png", "ROC curve"),
        ("pr_curve_baseline.png", "Precision–recall curve"),
        ("confidence_distribution_baseline.png", "Confidence distribution"),
    ]
    columns = st.columns(2)
    for index, (filename, caption) in enumerate(figures):
        path = FIGURES_DIR / filename
        if path.exists():
            columns[index % 2].image(str(path), caption=caption, use_container_width=True)
    errors_path = REPORTS_DIR / "error_samples_baseline.csv"
    if errors_path.exists():
        st.subheader("Most confidently wrong predictions")
        st.caption("Where the model fails hardest — sarcasm and mixed sentiment dominate.")
        st.dataframe(pd.read_csv(errors_path), hide_index=True, use_container_width=True)

st.divider()
st.warning(f"**Responsible use.** {RESPONSIBLE_USE_DISCLAIMER}")
