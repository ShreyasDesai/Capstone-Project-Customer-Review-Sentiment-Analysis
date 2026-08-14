"""Exploratory data analysis: generates every EDA figure and reports/eda_report.md.

Run with:
    python -m src.eda --offline-csv data/external/imdb_50k.csv
    python -m src.eda --sample-size 5000
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import DEFAULT_SAMPLE_SIZE, FIGURES_DIR, RANDOM_SEED, REPORTS_DIR
from src.data import describe, frames, load_imdb, load_imdb_csv

sns.set_theme(style="whitegrid")

# Words that dominate any English corpus and tell us nothing about sentiment.
STOPWORDS = {
    "the", "and", "a", "of", "to", "is", "in", "it", "i", "this", "that", "was", "as",
    "for", "with", "movie", "but", "film", "on", "not", "you", "are", "his", "have",
    "be", "he", "one", "all", "at", "by", "an", "they", "who", "so", "from", "like",
    "her", "or", "just", "about", "out", "if", "has", "there", "what", "some", "when",
    "she", "very", "up", "no", "time", "even", "would", "my", "which", "story", "only",
    "really", "see", "their", "had", "we", "were", "me", "well", "than", "much", "been",
    "get", "will", "into", "also", "do", "people", "other", "can", "how", "him", "most",
    "its", "make", "more", "s", "t", "then", "them", "could", "any", "made", "does",
}


def word_counts(texts: pd.Series, top_n: int = 20) -> list[tuple[str, int]]:
    counter: Counter[str] = Counter()
    for text in texts:
        for token in str(text).lower().split():
            token = token.strip(".,!?\"'();:-[]<>/*")
            if len(token) > 2 and token not in STOPWORDS and token.isalpha():
                counter[token] += 1
    return counter.most_common(top_n)


def figure_class_balance(train: pd.DataFrame) -> str:
    figure, axis = plt.subplots(figsize=(5, 4))
    counts = train["label"].map({0: "Negative", 1: "Positive"}).value_counts()
    sns.barplot(x=counts.index, y=counts.to_numpy(), ax=axis, hue=counts.index, legend=False)
    axis.bar_label(axis.containers[0], fmt="%d")
    axis.set(xlabel="", ylabel="Reviews", title="Class balance - training split")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "class_balance.png", dpi=160)
    plt.close(figure)
    return "class_balance.png"


def figure_length_distribution(train: pd.DataFrame) -> tuple[str, dict]:
    lengths = train["text"].str.split().str.len()
    frame = pd.DataFrame({
        "words": lengths,
        "sentiment": train["label"].map({0: "Negative", 1: "Positive"}),
    })
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(data=frame, x="words", hue="sentiment", bins=60, element="step",
                 ax=axes[0], common_norm=False)
    axes[0].set(xlim=(0, 1200), xlabel="Words per review", ylabel="Reviews",
                title="Review length distribution")
    sns.boxplot(data=frame, x="sentiment", y="words", ax=axes[1], hue="sentiment", legend=False)
    axes[1].set(ylim=(0, 1200), xlabel="", ylabel="Words per review",
                title="Length by sentiment")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "review_length_distribution.png", dpi=160)
    plt.close(figure)
    stats = {
        "mean_words": round(float(lengths.mean()), 1),
        "median_words": int(lengths.median()),
        "p95_words": int(lengths.quantile(0.95)),
        "max_words": int(lengths.max()),
        "min_words": int(lengths.min()),
        "share_over_256_words": round(float((lengths > 256).mean()), 4),
        "mean_words_negative": round(float(lengths[train["label"] == 0].mean()), 1),
        "mean_words_positive": round(float(lengths[train["label"] == 1].mean()), 1),
    }
    return "review_length_distribution.png", stats


def figure_top_words(train: pd.DataFrame) -> tuple[str, dict]:
    negative = word_counts(train.loc[train["label"] == 0, "text"])
    positive = word_counts(train.loc[train["label"] == 1, "text"])
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, data, title, colour in (
        (axes[0], negative, "Most frequent words - negative reviews", "#c0392b"),
        (axes[1], positive, "Most frequent words - positive reviews", "#1f8a4c"),
    ):
        words, counts = zip(*data)
        sns.barplot(x=list(counts), y=list(words), ax=axis, color=colour)
        axis.set(xlabel="Occurrences", ylabel="", title=title)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "top_words_by_class.png", dpi=160)
    plt.close(figure)
    return "top_words_by_class.png", {"negative": negative[:10], "positive": positive[:10]}


def figure_token_budget(train: pd.DataFrame, max_length: int = 256) -> tuple[str, dict]:
    """How much of each review survives the transformer's 256-token window.

    Word count is multiplied by ~1.3 to approximate WordPiece sub-word expansion,
    so this runs without needing the tokenizer (and therefore without network access).
    """
    approx_tokens = (train["text"].str.split().str.len() * 1.3).round()
    figure, axis = plt.subplots(figsize=(6, 4))
    sns.histplot(approx_tokens, bins=60, ax=axis, color="#2E86C1")
    axis.axvline(max_length, color="black", linestyle="--", linewidth=1.5,
                 label=f"MAX_SEQUENCE_LENGTH = {max_length}")
    axis.set(xlim=(0, 1500), xlabel="Approximate WordPiece tokens", ylabel="Reviews",
             title="Review length vs the transformer input window")
    axis.legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "token_budget.png", dpi=160)
    plt.close(figure)
    share = float((approx_tokens > max_length).mean())
    return "token_budget.png", {
        "max_length": max_length,
        "mean_approx_tokens": round(float(approx_tokens.mean()), 1),
        "share_truncated": round(share, 4),
    }


def build_report(summary, stats: dict, words: dict, tokens: dict, duplicates: int) -> str:
    neg = ", ".join(f"`{w}` ({c:,})" for w, c in words["negative"][:8])
    pos = ", ".join(f"`{w}` ({c:,})" for w, c in words["positive"][:8])
    return f"""# EDA Report - IMDb Customer Review Sentiment

Generated by `python -m src.eda`. Every number here is computed from the split
that the models actually train on, so the report and the metrics never drift apart.

## 1. Dataset overview

| Field | Value |
|---|---|
| Source | {summary.source} |
| Task | Binary sentiment classification (0 = Negative, 1 = Positive) |
| Training rows | {summary.train_rows:,} |
| Validation rows | {summary.validation_rows:,} |
| Test rows | {summary.test_rows:,} |
| Exact duplicate reviews removed | {duplicates:,} |
| Negative share (train) | {summary.negative_share_train:.1%} |
| Positive share (train) | {summary.positive_share_train:.1%} |

## 2. Data quality checks

- **Schema contract enforced in code.** `src.data.validate_frame` fails the run if
  `text` / `label` are missing, if any review is empty, or if a label falls outside
  {{0, 1}}. Bad data stops the pipeline rather than quietly degrading a metric.
- **Missing values:** none. IMDb ships complete review/label pairs.
- **Duplicates:** {duplicates:,} exact duplicate reviews were found and removed
  *before* splitting. This matters more than it looks - the same review landing in
  both train and test inflates every headline score. Removing them costs a little
  data and buys an honest evaluation.
- **HTML artefacts:** raw IMDb reviews contain `<br />` tags. These are stripped in
  `src.data.clean_text`; leaving them in would waste TF-IDF vocabulary slots and
  transformer tokens on markup.
- **Class balance:** the corpus is balanced by construction
  ({summary.negative_share_train:.1%} / {summary.positive_share_train:.1%}), so plain
  accuracy is a meaningful headline metric here - unlike an imbalanced problem where
  it would be misleading. Precision, recall, F1, ROC-AUC and PR-AUC are still reported
  because the deployment decision depends on the negative-recall side of the tradeoff.

![Class balance](figures/class_balance.png)

## 3. Review length

| Statistic | Words |
|---|---|
| Mean | {stats['mean_words']:,} |
| Median | {stats['median_words']:,} |
| 95th percentile | {stats['p95_words']:,} |
| Maximum | {stats['max_words']:,} |
| Minimum | {stats['min_words']:,} |
| Mean, negative reviews | {stats['mean_words_negative']:,} |
| Mean, positive reviews | {stats['mean_words_positive']:,} |

Reviews are long and heavily right-skewed: the median sits near
{stats['median_words']} words while the tail runs past {stats['p95_words']}.
Negative and positive reviews have very similar length profiles, so length itself
carries almost no class signal - the model has to read the words.

![Review length](figures/review_length_distribution.png)

## 4. Truncation risk for the transformer

`MAX_SEQUENCE_LENGTH` is {tokens['max_length']} tokens. Approximating WordPiece
expansion at ~1.3 tokens per word, the mean review is about
{tokens['mean_approx_tokens']:,.0f} tokens and **{tokens['share_truncated']:.1%} of
reviews exceed the input window**.

This is a real, documented limitation rather than a detail to bury: for those
reviews DistilBERT only sees the opening section. IMDb reviewers often state a
verdict early and qualify it later, which softens the impact, but a review whose
sentiment flips in its closing paragraph is a known failure mode. Fixing it properly
means a longer-context model or chunked inference with aggregation - both listed as
future work.

![Token budget](figures/token_budget.png)

## 5. Vocabulary signal

Most frequent content words after stop-word removal:

- **Negative reviews:** {neg}
- **Positive reviews:** {pos}

The two lists overlap heavily on topic words (`good`, `bad`, `characters`) which is
exactly why a bag-of-words model needs bigrams: `not good` and `good` are opposite
signals that unigrams collapse together. The baseline therefore uses `ngram_range=(1, 2)`.

![Top words](figures/top_words_by_class.png)

## 6. What the EDA implies for modelling

1. Balanced classes -> accuracy is usable as a headline, but report the full metric set.
2. Duplicates exist -> deduplicate before splitting, or the evaluation lies.
3. Long, skewed reviews -> truncation is the transformer's main structural limitation.
4. Negation matters -> bigrams for the baseline, contextual attention for the transformer.
5. Similar length across classes -> no cheap length-based shortcut for the model to exploit.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--offline-csv", type=str, default=None)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    sample_size = None if args.full else args.sample_size
    splits = (load_imdb_csv(args.offline_csv, sample_size, args.seed)
              if args.offline_csv else load_imdb(sample_size, args.seed))
    summary = describe(splits)
    train = frames(splits)["train"]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    figure_class_balance(train)
    _, length_stats = figure_length_distribution(train)
    _, words = figure_top_words(train)
    _, token_stats = figure_token_budget(train)

    report = build_report(summary, length_stats, words, token_stats, summary.duplicates_removed)
    (REPORTS_DIR / "eda_report.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / "eda_stats.json").write_text(
        json.dumps({"dataset": summary.as_dict(), "length": length_stats,
                    "tokens": token_stats, "top_words": words}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"dataset": summary.as_dict(), "length": length_stats,
                      "tokens": token_stats}, indent=2))


if __name__ == "__main__":
    main()
