"""Author the four project notebooks from source (run once; not part of the pipeline).

Keeping the notebook source in a script means the notebooks can be regenerated and
re-executed deterministically instead of drifting as they are hand-edited.

    python build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_validation_eda.ipynb
"""

from __future__ import annotations

import nbformat as nbf

LOADER = """\
# The notebooks prefer the Hugging Face Hub and fall back to the local CSV copy of the
# same 50,000-review IMDb corpus when the Hub is unreachable (offline reproduction).
from src.data import describe, load_imdb, load_imdb_csv

def load_reviews(sample_size=5000, seed=42):
    try:
        return load_imdb(sample_size=sample_size, seed=seed)
    except Exception as error:
        print(f"Hugging Face Hub unavailable ({type(error).__name__}); using the local CSV copy.")
        return load_imdb_csv(sample_size=sample_size, seed=seed)
"""


def notebook(cells: list) -> nbf.NotebookNode:
    book = nbf.v4.new_notebook()
    book.cells = cells
    book.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    return book


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(text: str):
    return nbf.v4.new_code_cell(text)


# --------------------------------------------------------------------------- 01
nb01 = notebook([
    md("""# 01 — Data validation and exploratory data analysis

Companion to `src/data.py` and `src/eda.py`. Everything here runs against the same
loading and validation code the training scripts use, so the EDA and the models can
never disagree about what the data is.

**Questions this notebook answers**

1. Is the data structurally valid, and what happens when it is not?
2. Are the classes balanced, and does that make accuracy a usable headline metric?
3. Are there duplicates, and what would leaving them in cost us?
4. How long are the reviews, and how much gets cut by a 256-token transformer window?
5. Does the vocabulary suggest a bag-of-words model needs bigrams?"""),
    code("""import sys, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
pd.set_option("display.max_colwidth", 120)"""),
    code(LOADER),
    md("## 1. Load and describe the splits"),
    code("""splits = load_reviews(sample_size=5000)
summary = describe(splits)
summary"""),
    code("""train = splits["train"]
print(f"Train:      {len(splits['train']):,} rows")
print(f"Validation: {len(splits['validation']):,} rows")
print(f"Test:       {len(splits['test']):,} rows")
train.head(3)"""),
    md("""## 2. The data contract

`validate_frame` is not decorative — it is the guard that stops a malformed split from
reaching a model and quietly degrading a metric. Below, each deliberately broken frame
raises before any training could start."""),
    code("""from src.data import validate_frame

broken = {
    "missing label column": pd.DataFrame({"text": ["a review"]}),
    "empty review text":    pd.DataFrame({"text": ["   "], "label": [1]}),
    "label out of range":   pd.DataFrame({"text": ["a review"], "label": [7]}),
}
for name, frame in broken.items():
    try:
        validate_frame(frame, name)
        print(f"{name:24s} -> PASSED (unexpected)")
    except ValueError as error:
        print(f"{name:24s} -> rejected: {error}")"""),
    md("""## 3. Class balance

IMDb is balanced by construction. That is worth stating explicitly because it decides
which metrics are meaningful: with a 50/50 split, accuracy is informative. In an
imbalanced problem it would not be, and PR-AUC would have to carry the headline."""),
    code("""counts = train["label"].map({0: "Negative", 1: "Positive"}).value_counts()
print(counts)
print()
print((counts / counts.sum()).round(4))

fig, ax = plt.subplots(figsize=(5, 3.5))
sns.barplot(x=counts.index, y=counts.to_numpy(), hue=counts.index, legend=False, ax=ax)
ax.bar_label(ax.containers[0], fmt="%d")
ax.set(title="Class balance — training split", xlabel="", ylabel="Reviews")
plt.tight_layout(); plt.show()"""),
    md("""## 4. Duplicates and leakage

Exact duplicate reviews exist in the raw corpus. `src.data` removes them **before**
splitting. The reason is not tidiness: a duplicate that lands in both train and test
means the model is scored on a review it memorised, and every headline metric moves up
for no real reason."""),
    code("""print(f"Duplicate reviews removed during loading: {summary.duplicates_removed:,}")
print(f"Duplicates remaining in the training split: {train['text'].duplicated().sum()}")
overlap = set(splits["train"]["text"]) & set(splits["test"]["text"])
print(f"Reviews appearing in both train and test:   {len(overlap)}")"""),
    md("## 5. Review length"),
    code("""lengths = train["text"].str.split().str.len()
frame = pd.DataFrame({"words": lengths,
                      "sentiment": train["label"].map({0: "Negative", 1: "Positive"})})
display(lengths.describe().round(1).to_frame("words"))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(data=frame, x="words", hue="sentiment", bins=60, element="step",
             common_norm=False, ax=axes[0])
axes[0].set(xlim=(0, 1200), title="Review length distribution", xlabel="Words per review")
sns.boxplot(data=frame, x="sentiment", y="words", hue="sentiment", legend=False, ax=axes[1])
axes[1].set(ylim=(0, 1200), title="Length by sentiment", xlabel="")
plt.tight_layout(); plt.show()

print(f"Mean words, negative reviews: {lengths[train.label == 0].mean():.1f}")
print(f"Mean words, positive reviews: {lengths[train.label == 1].mean():.1f}")"""),
    md("""Negative and positive reviews have near-identical length profiles. That is a useful
negative result: there is no cheap length-based shortcut for the model to exploit, so
whatever it learns has to come from the words."""),
    md("""## 6. Truncation risk for the transformer

`MAX_SEQUENCE_LENGTH` is 256 tokens. Approximating WordPiece expansion at ~1.3 tokens
per word, we can measure how many reviews the transformer only partially reads."""),
    code("""from src.config import MAX_SEQUENCE_LENGTH

approx_tokens = (lengths * 1.3).round()
share = (approx_tokens > MAX_SEQUENCE_LENGTH).mean()
print(f"Mean approximate tokens:           {approx_tokens.mean():.0f}")
print(f"Share exceeding {MAX_SEQUENCE_LENGTH} tokens:        {share:.1%}")

fig, ax = plt.subplots(figsize=(6, 3.5))
sns.histplot(approx_tokens, bins=60, ax=ax, color="#2E86C1")
ax.axvline(MAX_SEQUENCE_LENGTH, color="black", linestyle="--",
           label=f"MAX_SEQUENCE_LENGTH = {MAX_SEQUENCE_LENGTH}")
ax.set(xlim=(0, 1500), title="Review length vs the transformer input window",
       xlabel="Approximate WordPiece tokens", ylabel="Reviews")
ax.legend(); plt.tight_layout(); plt.show()"""),
    md("""This is the transformer's main structural limitation and it is reported rather than
buried. For the affected reviews DistilBERT reads only the opening section. IMDb
reviewers usually state a verdict early and qualify it later, which softens the impact —
but a review whose sentiment flips in its final paragraph is a known failure mode.
Fixing it properly needs chunked inference with aggregation, or a longer-context model."""),
    md("## 7. Vocabulary signal"),
    code("""from src.eda import word_counts

negative = word_counts(train.loc[train.label == 0, "text"], top_n=15)
positive = word_counts(train.loc[train.label == 1, "text"], top_n=15)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, data, title, colour in (
    (axes[0], negative, "Most frequent words — negative", "#c0392b"),
    (axes[1], positive, "Most frequent words — positive", "#1f8a4c"),
):
    words, values = zip(*data)
    sns.barplot(x=list(values), y=list(words), color=colour, ax=ax)
    ax.set(title=title, xlabel="Occurrences", ylabel="")
plt.tight_layout(); plt.show()"""),
    md("""The two lists overlap heavily on topic words. That overlap is the argument for
bigrams: `not good` and `good` are opposite signals that a unigram model collapses into
the same feature. The baseline therefore uses `ngram_range=(1, 2)`.

## 8. What the EDA implies for modelling

1. Balanced classes → accuracy is usable as a headline, but report the full metric set.
2. Duplicates exist → deduplicate before splitting, or the evaluation lies.
3. Long, skewed reviews → truncation is the transformer's main structural limitation.
4. Negation matters → bigrams for the baseline, contextual attention for the transformer.
5. Similar length across classes → no length shortcut available to the model.

Run `python -m src.eda --full` to regenerate `reports/eda_report.md` and every figure
on the complete corpus."""),
])

# --------------------------------------------------------------------------- 02
nb02 = notebook([
    md("""# 02 — Baseline: TF-IDF + Logistic Regression

The baseline exists to be beaten honestly. A transformer that beats a straw man proves
nothing; a transformer that beats a well-tuned linear model on the same split proves
something.

This notebook trains the pipeline in memory and evaluates it. It deliberately does
**not** overwrite the committed artefacts in `reports/` — regenerate those with
`python -m src.train_baseline --full`."""),
    code("""import sys, warnings, time
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
pd.set_option("display.max_colwidth", 150)"""),
    code(LOADER),
    code("""from src.train_baseline import build_pipeline, top_features
from src.evaluate import compute_metrics, threshold_sweep, collect_error_samples

splits = load_reviews(sample_size=5000)
model = build_pipeline()
model"""),
    md("## 1. Fit"),
    code("""start = time.perf_counter()
model.fit(splits["train"]["text"], splits["train"]["label"])
print(f"Training time: {time.perf_counter() - start:.2f}s")
print(f"Vocabulary size: {len(model.named_steps['tfidf'].vocabulary_):,} features")"""),
    md("## 2. Evaluate on the held-out test split"),
    code("""start = time.perf_counter()
probabilities = model.predict_proba(splits["test"]["text"])[:, 1]
elapsed = time.perf_counter() - start

metrics = compute_metrics(splits["test"]["label"], probabilities, latency_seconds=elapsed)
pd.Series(metrics).to_frame("value")"""),
    code("""from sklearn.metrics import confusion_matrix, classification_report

y_true = splits["test"]["label"].to_numpy()
y_pred = (probabilities >= 0.5).astype(int)

print(classification_report(y_true, y_pred, target_names=["Negative", "Positive"]))

fig, ax = plt.subplots(figsize=(4.5, 3.8))
sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"], ax=ax)
ax.set(xlabel="Predicted", ylabel="True", title="Baseline confusion matrix")
plt.tight_layout(); plt.show()"""),
    md("""## 3. Interpretability — what the model actually learned

This is the baseline's real advantage over the transformer. Every coefficient maps back
to a readable n-gram, so the model can be audited rather than trusted."""),
    code("""features = top_features(model, k=15)
comparison = pd.DataFrame({
    "positive n-gram": [w for w, _ in features["most_positive"]],
    "weight (+)":      [round(v, 3) for _, v in features["most_positive"]],
    "negative n-gram": [w for w, _ in features["most_negative"]],
    "weight (-)":      [round(v, 3) for _, v in features["most_negative"]],
})
comparison"""),
    md("## 4. Threshold behaviour"),
    code("""sweep = threshold_sweep(y_true, probabilities)
best = sweep.loc[sweep.f1.idxmax()]
print(f"F1-optimal threshold: {best.threshold} (F1 = {best.f1:.4f})")

fig, ax = plt.subplots(figsize=(6.5, 4))
for column in ("precision", "recall", "f1"):
    ax.plot(sweep.threshold, sweep[column], marker="o", markersize=3, label=column)
ax.axvline(0.5, color="black", linestyle="--", linewidth=1, label="deployed threshold")
ax.set(xlabel="Decision threshold", ylabel="Score", title="Precision / recall trade-off")
ax.legend(); plt.tight_layout(); plt.show()"""),
    md("""Because the classes are balanced, 0.5 sits close to the F1 optimum. The sweep is kept
anyway, because the *operational* threshold is a business choice: a support queue that
must not miss angry customers should lower the positive threshold to raise negative
recall, accepting more false escalations in exchange."""),
    md("## 5. Where the baseline fails"),
    code("""errors = collect_error_samples(splits["test"]["text"].tolist(), y_true, probabilities, top_n=8)
errors[["true_label", "predicted_label", "confidence", "review"]]"""),
    md("""Reading the failures matters more than the headline number. The recurring patterns are
sarcasm and ironic praise, genuinely mixed sentiment, and label noise — IMDb labels come
from star ratings, so a warmly-worded review attached to a low rating is labelled
negative and the model is "wrong" for reading the text correctly.

## 6. Reproduce the committed artefacts

```bash
python -m src.train_baseline --full
python -m src.make_reports
```"""),
])

# --------------------------------------------------------------------------- 03
nb03 = notebook([
    md("""# 03 — Fine-tuning DistilBERT

> **Requires access to the Hugging Face Hub** to download `distilbert-base-uncased`,
> and a GPU is strongly recommended. On CPU expect roughly 30–60 minutes for the
> 5,000-review configuration below.
>
> This notebook calls the same code as `python -m src.train_transformer`, so running
> either produces identical artefacts. Prefer the CLI for the run you intend to report;
> use this notebook to inspect the steps.

**Why DistilBERT rather than BERT-base.** It is a 6-layer distillation of BERT-base:
roughly 40% smaller and 60% faster at about 97% of the language understanding. For a
triage service where latency decides what can actually be served, that trade is the
right one."""),
    code("""import sys, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

print(f"torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")"""),
    code(LOADER),
    md("## 1. Load data and tokenizer"),
    code("""from datasets import Dataset
from transformers import AutoTokenizer
from src.config import MAX_SEQUENCE_LENGTH, TRANSFORMER_CHECKPOINT

splits = load_reviews(sample_size=5000)
tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_CHECKPOINT)

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=MAX_SEQUENCE_LENGTH)

encoded = {
    name: Dataset.from_pandas(frame[["text", "label"]], preserve_index=False).map(tokenize, batched=True)
    for name, frame in splits.items() if not name.startswith("_")
}
encoded["train"]"""),
    md("""### How much is truncated?

Worth measuring with the real tokenizer rather than the word-count approximation used in
notebook 01."""),
    code("""token_lengths = [len(ids) for ids in tokenizer(
    splits["train"]["text"].tolist(), truncation=False)["input_ids"]]
token_lengths = pd.Series(token_lengths)
print(token_lengths.describe().round(1))
print(f"\\nShare exceeding {MAX_SEQUENCE_LENGTH} tokens: "
      f"{(token_lengths > MAX_SEQUENCE_LENGTH).mean():.1%}")"""),
    md("## 2. Fine-tune"),
    code("""from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding,
                          Trainer, TrainingArguments)
from src.config import (EVAL_BATCH_SIZE, LEARNING_RATE, MODELS_DIR, NUM_EPOCHS,
                        NUM_LABELS, RANDOM_SEED, TRAIN_BATCH_SIZE, WEIGHT_DECAY)
from src.train_transformer import build_training_arguments

model = AutoModelForSequenceClassification.from_pretrained(
    TRANSFORMER_CHECKPOINT, num_labels=NUM_LABELS,
    id2label={0: "NEGATIVE", 1: "POSITIVE"}, label2id={"NEGATIVE": 0, "POSITIVE": 1},
)

training_args = build_training_arguments(
    TrainingArguments,
    output_dir=str(MODELS_DIR / "transformer_training"),
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    num_train_epochs=NUM_EPOCHS,
    weight_decay=WEIGHT_DECAY,
    eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
    load_best_model_at_end=True, metric_for_best_model="eval_loss",
    greater_is_better=False, save_total_limit=1, seed=RANDOM_SEED,
    report_to="none", fp16=torch.cuda.is_available(),
)

trainer = Trainer(
    model=model, args=training_args,
    train_dataset=encoded["train"], eval_dataset=encoded["validation"],
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
)
trainer.train()"""),
    md("## 3. Training curve"),
    code("""from src.train_transformer import plot_training_curve
import matplotlib.pyplot as plt
from PIL import Image

history = [h for h in trainer.state.log_history if isinstance(h, dict)]
path = plot_training_curve(history)
pd.DataFrame(history)[["epoch", "loss", "eval_loss"]].dropna(how="all")"""),
    md("""Training and validation loss should fall together. Validation loss turning upward
while training loss keeps falling is the overfitting signal — `load_best_model_at_end`
guards against shipping that checkpoint."""),
    md("## 4. Evaluate on the held-out test split"),
    code("""import time
from src.evaluate import compute_metrics

start = time.perf_counter()
prediction = trainer.predict(encoded["test"])
elapsed = time.perf_counter() - start

logits = torch.tensor(np.asarray(prediction.predictions))
probabilities = torch.softmax(logits, dim=1).numpy()[:, 1]

metrics = compute_metrics(splits["test"]["label"], probabilities, latency_seconds=elapsed)
pd.Series(metrics).to_frame("value")"""),
    md("## 5. Sanity-check on held-out examples, including the known failure case"),
    code("""examples = [
    "An absorbing film with a terrific cast and a warm ending.",
    "The plot is confusing, the pacing drags, and the dialogue feels wooden.",
    "It has some memorable scenes, although the middle act loses momentum.",
    "Wonderful — another three hours of nothing happening.",
]
batch = tokenizer(examples, truncation=True, max_length=MAX_SEQUENCE_LENGTH,
                  padding=True, return_tensors="pt")
with torch.no_grad():
    scores = torch.softmax(model(**batch).logits, dim=1)[:, 1].numpy()

pd.DataFrame({
    "review": examples,
    "positive probability": scores.round(4),
    "prediction": ["Positive" if s >= 0.5 else "Negative" for s in scores],
})"""),
    md("""The fourth example is sarcasm. If the model reads it as positive, that is the
documented failure mode — surface-positive vocabulary outweighing intent — and it
belongs in the report rather than being quietly dropped.

## 6. Save and regenerate the reports

```bash
python -m src.train_transformer --sample-size 5000 --epochs 2
python -m src.make_reports
```

`make_reports` rewrites the comparison table, the comparison chart,
`reports/evaluation_report.md`, `models/final_model_config.json`, and the results blocks
in `README.md` and `REPORT.md` — all from the metrics JSON, so nothing is typed by
hand."""),
])

# --------------------------------------------------------------------------- 04
nb04 = notebook([
    md("""# 04 — Model comparison and final evaluation

Reads the metrics written by the training runs and assembles the comparison that drives
model selection. Nothing is recomputed here, so this notebook and
`reports/evaluation_report.md` cannot disagree."""),
    code("""import sys, json
sys.path.insert(0, "..")

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from src.config import FIGURES_DIR, REPORTS_DIR
pd.set_option("display.max_colwidth", 150)"""),
    md("## 1. Load whatever has been trained"),
    code("""def load(name):
    path = REPORTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

available = {
    "TF-IDF + Logistic Regression": load("metrics_baseline.json"),
    "DistilBERT (fine-tuned)":      load("metrics_distilbert.json"),
}
for name, metrics in available.items():
    print(f"{name:32s} {'available' if metrics else 'not yet trained'}")"""),
    md("## 2. Comparison table"),
    code("""headline = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
            "mean_latency_ms", "n_test"]
table = pd.DataFrame({
    name: {k: metrics.get(k) for k in headline}
    for name, metrics in available.items() if metrics
})
table"""),
    md("## 3. Per-class performance"),
    code("""for name, metrics in available.items():
    if not metrics or "per_class" not in metrics:
        continue
    print(f"\\n{name}")
    rows = {k: v for k, v in metrics["per_class"].items() if k in ("Negative", "Positive")}
    display(pd.DataFrame(rows).T.round(4))"""),
    md("## 4. Confusion matrices"),
    code("""for name, metrics in available.items():
    if not metrics or "confusion_matrix" not in metrics:
        continue
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    print(f"\\n{name}")
    display(pd.DataFrame([[tn, fp], [fn, tp]],
                         index=["Actual Negative", "Actual Positive"],
                         columns=["Predicted Negative", "Predicted Positive"]))
    print(f"  False positives: {fp:,}   False negatives: {fn:,}")"""),
    md("## 5. Generated figures"),
    code("""from IPython.display import Image, display as show

for figure in ["model_comparison.png", "confusion_matrix_baseline.png",
               "roc_curve_baseline.png", "pr_curve_baseline.png",
               "confidence_distribution_baseline.png", "confusion_matrix_distilbert.png",
               "roc_curve_distilbert.png", "training_curve.png"]:
    path = FIGURES_DIR / figure
    if path.exists():
        print(figure)
        show(Image(filename=str(path), width=520))"""),
    md("## 6. Error analysis"),
    code("""for prefix in ("baseline", "distilbert"):
    path = REPORTS_DIR / f"error_samples_{prefix}.csv"
    if path.exists():
        print(f"\\nMost confidently wrong — {prefix}")
        display(pd.read_csv(path).head(5)[
            ["true_label", "predicted_label", "confidence", "review"]])"""),
    md("""## 7. Model selection

Selection is on **F1 on the held-out test split**, with inference latency and
operational simplicity as tie-breakers. `python -m src.make_reports` applies exactly
this rule and writes the outcome to `models/final_model_config.json`, which is what the
FastAPI service and the Streamlit app load.

Trade-off worth stating out loud: the baseline is orders of magnitude faster and fully
interpretable; the transformer handles negation and context that bag-of-words cannot.
If the accuracy gap is small, the baseline may still be the better *product* decision —
the metric alone does not settle it."""),
    code("""config_path = Path("..") / "models" / "final_model_config.json"
if config_path.exists():
    print(json.dumps(json.loads(config_path.read_text()), indent=2))
else:
    print("Run `python -m src.make_reports` to generate models/final_model_config.json")"""),
])


def main() -> None:
    from pathlib import Path

    out = Path(__file__).parent / "notebooks"
    out.mkdir(exist_ok=True)
    for name, book in (
        ("01_data_validation_eda.ipynb", nb01),
        ("02_baseline_model.ipynb", nb02),
        ("03_distilbert_model.ipynb", nb03),
        ("04_evaluation.ipynb", nb04),
    ):
        nbf.write(book, out / name)
        print(f"wrote notebooks/{name}")


if __name__ == "__main__":
    main()
