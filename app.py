"""Streamlit deployment prototype for IMDb review sentiment."""

import pandas as pd
import streamlit as st

from src.config import MODELS_DIR, REPORTS_DIR
from src.predict import load_baseline, predict_baseline

st.set_page_config(page_title="Review Sentiment", page_icon="Review", layout="wide")
st.title("Customer Review Sentiment Analysis")
st.caption("TF-IDF + Logistic Regression prototype trained through the reproducible IMDb pipeline.")

@st.cache_resource
def get_model():
    return load_baseline(MODELS_DIR / "baseline_tfidf_logreg.joblib")

with st.sidebar:
    st.header("Model information")
    st.write("**Current model:** TF-IDF + Logistic Regression")
    st.write("**Labels:** 0 = Negative, 1 = Positive")
    st.info("For a transformer version, run `python -m src.train_transformer` and update the deployment artifact.")

review = st.text_area("Paste a customer or movie review", value="The story started slowly, but the performances were excellent and the ending was satisfying.", height=150)
try:
    model = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.code("python -m src.train_baseline --sample-size 5000", language="bash")
    st.stop()

if st.button("Analyse sentiment", type="primary"):
    result = predict_baseline(model, review)
    left, middle, right = st.columns(3)
    left.metric("Sentiment", result["sentiment"])
    middle.metric("Confidence", f"{result['confidence']:.1%}")
    right.metric("Positive probability", f"{result['positive_probability']:.1%}")
    st.progress(float(result["positive_probability"]), text="Probability of positive sentiment")

st.subheader("Sample predictions")
samples = pd.DataFrame([
    {"Review": "An absorbing film with a terrific cast and a warm ending.", "Expected": "Positive"},
    {"Review": "The plot is confusing, the pacing drags, and the dialogue feels wooden.", "Expected": "Negative"},
    {"Review": "It has some memorable scenes, although the middle act loses momentum.", "Expected": "Mixed / uncertain"},
])
samples["Model output"] = samples["Review"].map(lambda text: predict_baseline(model, text)["sentiment"])
st.dataframe(samples, hide_index=True, use_container_width=True)
st.subheader("Known limitation")
st.warning("Sarcasm, nuanced mixed reviews, and domain-specific language can be misclassified. Use this as triage support, not as the sole basis for a customer-service decision.")
metrics_file = REPORTS_DIR / "metrics_baseline.json"
if metrics_file.exists():
    st.subheader("Latest recorded test metrics")
    st.json(metrics_file.read_text(encoding="utf-8"))
