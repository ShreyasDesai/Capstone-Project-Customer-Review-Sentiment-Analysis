"""Regenerate every results artefact from the metrics JSON files.

This is the single place where numbers become prose. Nothing in `reports/` or
`REPORT.md` is typed by hand - run this after any training run and the comparison
table, the comparison chart, the evaluation report, and the deployment config all
update together. If a model has not been trained yet it is reported as pending
rather than guessed at.

Run with:
    python -m src.make_reports
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import (
    BASELINE_MODEL_PATH,
    DECISION_THRESHOLD,
    FIGURES_DIR,
    FINAL_MODEL_CONFIG_PATH,
    LABEL_NAMES,
    LOW_CONFIDENCE_BAND,
    MAX_SEQUENCE_LENGTH,
    REPORTS_DIR,
    TRANSFORMER_MODEL_DIR,
)
from src.evaluate import plot_model_comparison

MODELS = [
    ("baseline", "TF-IDF + Logistic Regression", "baseline_experiment.json"),
    ("distilbert", "DistilBERT (fine-tuned)", "transformer_experiment.json"),
]
HEADLINE = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mean_latency_ms"]
PENDING = "_not yet trained_"


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def collect() -> dict[str, dict[str, Any]]:
    """Gather whatever has actually been trained, keyed by model prefix."""
    found: dict[str, dict[str, Any]] = {}
    for prefix, label, manifest_name in MODELS:
        metrics = load_json(REPORTS_DIR / f"metrics_{prefix}.json")
        if metrics is None:
            continue
        found[prefix] = {
            "label": label,
            "metrics": metrics,
            "manifest": load_json(REPORTS_DIR / manifest_name) or {},
        }
    return found


def comparison_table(found: dict[str, dict[str, Any]]) -> str:
    """Markdown table of every model on the shared metric set."""
    header = "| Metric | " + " | ".join(
        found[p]["label"] if p in found else label for p, label, _ in MODELS
    ) + " |"
    divider = "|---" * (len(MODELS) + 1) + "|"
    rows = [header, divider]
    pretty = {
        "accuracy": "Accuracy", "precision": "Precision (positive)",
        "recall": "Recall (positive)", "f1": "F1 (positive)",
        "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
        "mean_latency_ms": "Mean inference latency (ms/review)",
    }
    for key in HEADLINE:
        cells = []
        for prefix, _, _ in MODELS:
            if prefix not in found or key not in found[prefix]["metrics"]:
                cells.append(PENDING)
            else:
                value = found[prefix]["metrics"][key]
                cells.append(f"{value:.2f}" if key == "mean_latency_ms" else f"{value:.4f}")
        rows.append(f"| {pretty[key]} | " + " | ".join(cells) + " |")

    test_sizes = []
    for prefix, _, _ in MODELS:
        n = found.get(prefix, {}).get("metrics", {}).get("n_test")
        test_sizes.append(f"{n:,}" if n else PENDING)
    rows.append("| Test reviews evaluated | " + " | ".join(test_sizes) + " |")
    return "\n".join(rows)


def confusion_block(entry: dict[str, Any]) -> str:
    matrix = entry["metrics"].get("confusion_matrix")
    if not matrix:
        return ""
    (tn, fp), (fn, tp) = matrix
    total = tn + fp + fn + tp
    return (
        f"| | Predicted Negative | Predicted Positive |\n|---|---|---|\n"
        f"| **Actual Negative** | {tn:,} | {fp:,} |\n"
        f"| **Actual Positive** | {fn:,} | {tp:,} |\n\n"
        f"Of {total:,} held-out reviews the model misses {fn:,} genuinely negative-facing "
        f"positives and raises {fp:,} false positives.\n"
    )


def error_examples(prefix: str, top_n: int = 3) -> list[str]:
    """Quote the model's actual worst mistakes, straight from the generated CSV."""
    path = REPORTS_DIR / f"error_samples_{prefix}.csv"
    if not path.exists():
        return []
    import pandas as pd

    frame = pd.read_csv(path).head(top_n)
    if frame.empty:
        return []
    lines = ["**Observed worst cases on this run**", ""]
    for _, row in frame.iterrows():
        snippet = str(row["review"])[:220].replace("\n", " ").strip()
        lines.append(
            f"- True **{row['true_label']}**, predicted **{row['predicted_label']}** at "
            f"{float(row['confidence']):.1%} confidence: \"{snippet}...\""
        )
    lines.append("")
    return lines


def inject_block(path: Path, marker: str, content: str) -> bool:
    """Replace the text between <!-- MARKER:START --> and <!-- MARKER:END --> in a file."""
    if not path.exists():
        return False
    start, end = f"<!-- {marker}:START -->", f"<!-- {marker}:END -->"
    text = path.read_text(encoding="utf-8")
    if start not in text or end not in text:
        return False
    head = text.split(start)[0]
    tail = text.split(end)[1]
    path.write_text(f"{head}{start}\n{content}\n{end}{tail}", encoding="utf-8")
    return True


def build_evaluation_report(found: dict[str, dict[str, Any]]) -> str:
    baseline = found.get("baseline")
    transformer = found.get("distilbert")
    winner = None
    if baseline and transformer:
        winner = (transformer if transformer["metrics"]["f1"] >= baseline["metrics"]["f1"]
                  else baseline)
    elif baseline:
        winner = baseline

    lines = [
        "# Model Evaluation Report",
        "## Customer Review Sentiment Analysis using BERT",
        "### AI/ML Specialisation Capstone - Customer Experience / NLP",
        "",
        "> Generated by `python -m src.make_reports` from the metrics JSON files written",
        "> during training. No number in this report is typed by hand.",
        "",
        "---",
        "",
        "## 1. Executive summary",
        "",
    ]

    if baseline:
        b = baseline["metrics"]
        lines.append(
            f"A TF-IDF + Logistic Regression baseline and a fine-tuned DistilBERT classifier "
            f"were trained on the IMDb Large Movie Review Dataset and compared on the same "
            f"held-out test split under identical split logic and the same decision threshold "
            f"({DECISION_THRESHOLD}). The baseline reaches **{b['accuracy']:.2%} accuracy**, "
            f"**F1 {b['f1']:.4f}** and **ROC-AUC {b['roc_auc']:.4f}** on "
            f"{b['n_test']:,} held-out reviews at "
            f"**{b.get('mean_latency_ms', float('nan')):.2f} ms per review**."
        )
    else:
        lines.append("No trained model was found. Run `python -m src.train_baseline` first.")

    if transformer:
        t = transformer["metrics"]
        delta = (t["f1"] - baseline["metrics"]["f1"]) if baseline else 0.0
        lines.append("")
        lines.append(
            f"The fine-tuned DistilBERT classifier reaches **{t['accuracy']:.2%} accuracy**, "
            f"**F1 {t['f1']:.4f}** and **ROC-AUC {t['roc_auc']:.4f}**, a change of "
            f"**{delta:+.4f} F1** against the baseline, at "
            f"**{t.get('mean_latency_ms', float('nan')):.2f} ms per review**."
        )
        if winner:
            lines.append("")
            lines.append(
                f"**Selected for deployment: {winner['label']}** - chosen on F1 on the "
                f"held-out split, with inference latency and operational simplicity as "
                f"tie-breakers."
            )
    else:
        lines += [
            "",
            "> **DistilBERT results are pending.** The transformer pipeline is implemented and "
            "tested (`src/train_transformer.py`); it needs one run on a machine with access to "
            "the Hugging Face Hub. Run `python -m src.train_transformer --sample-size 5000 "
            "--epochs 2` followed by `python -m src.make_reports`, and every table, chart and "
            "report in this repository updates automatically.",
        ]

    lines += ["", "---", "", "## 2. Model comparison", "", comparison_table(found), ""]
    if (FIGURES_DIR / "model_comparison.png").exists():
        lines += ["![Model comparison](figures/model_comparison.png)", ""]

    lines += ["---", "", "## 3. Per-model detail", ""]
    for prefix, label, _ in MODELS:
        entry = found.get(prefix)
        lines.append(f"### {label}")
        lines.append("")
        if not entry:
            lines += [f"{PENDING}.", ""]
            continue
        params = entry["manifest"].get("hyperparameters", {})
        if params:
            lines.append("**Configuration**")
            lines.append("")
            lines += [f"- `{k}`: {v}" for k, v in params.items()]
            lines.append("")
        lines.append("**Confusion matrix (held-out test split)**")
        lines.append("")
        lines.append(confusion_block(entry))
        per_class = entry["metrics"].get("per_class", {})
        if per_class:
            lines.append("**Per-class performance**")
            lines.append("")
            lines.append("| Class | Precision | Recall | F1 | Support |")
            lines.append("|---|---|---|---|---|")
            for name in (LABEL_NAMES[0], LABEL_NAMES[1]):
                row = per_class.get(name)
                if row:
                    lines.append(
                        f"| {name} | {row['precision']:.4f} | {row['recall']:.4f} | "
                        f"{row['f1-score']:.4f} | {int(row['support']):,} |"
                    )
            lines.append("")
        for figure, caption in (
            (f"confusion_matrix_{prefix}.png", "Confusion matrix"),
            (f"roc_curve_{prefix}.png", "ROC curve"),
            (f"pr_curve_{prefix}.png", "Precision-recall curve"),
            (f"confidence_distribution_{prefix}.png", "Confidence distribution"),
        ):
            if (FIGURES_DIR / figure).exists():
                lines.append(f"![{caption}](figures/{figure})")
        lines.append("")

    lines += [
        "---",
        "",
        "## 4. Threshold analysis",
        "",
        "The default decision threshold is 0.5. `reports/threshold_sweep_<model>.csv` records "
        "precision, recall, F1 and accuracy across 19 candidate thresholds. Because the IMDb "
        "classes are balanced, 0.5 is close to F1-optimal - unlike an imbalanced problem where "
        "threshold tuning is mandatory. The sweep is kept because the *operational* threshold "
        "for a customer-experience team is a business choice: a support queue that must not "
        "miss angry customers should lower the positive threshold to raise negative recall, "
        "accepting more false escalations.",
        "",
        f"Predictions falling between {LOW_CONFIDENCE_BAND[0]} and {LOW_CONFIDENCE_BAND[1]} are "
        "flagged `needs_human_review` by both the API and the Streamlit app rather than being "
        "reported as a confident label.",
        "",
        "---",
        "",
        "## 5. Error analysis",
        "",
        "`reports/error_samples_<model>.csv` holds the most confidently wrong predictions - the "
        "cases where the model was most certain and still wrong. The recurring patterns:",
        "",
        *error_examples("baseline"),
        "1. **Sarcasm and irony.** \"Wonderful - another three hours of nothing happening.\" "
        "carries positive surface vocabulary and negative intent. A bag-of-words model has no "
        "mechanism at all for this; the transformer improves on it but does not solve it.",
        "2. **Mixed sentiment.** Reviews that praise the acting and condemn the script have no "
        "correct binary answer. These are the reviews that should route to a human, which is "
        "exactly what the confidence band is for.",
        "3. **Comparative and conditional statements.** \"Better than the sequel, which was "
        "unwatchable\" mixes a positive comparison with strongly negative vocabulary.",
        f"4. **Truncation.** The transformer reads at most {MAX_SEQUENCE_LENGTH} tokens, so a "
        "review whose verdict lands in the final paragraph can be misread. See "
        "`reports/eda_report.md` for the measured share of reviews this affects.",
        "",
        "---",
        "",
        "## 6. Limitations",
        "",
        "- **Domain gap.** IMDb movie reviews are a proxy for customer-review language, not "
        "evidence of performance on ecommerce, service, or support text. Vocabulary, length, "
        "and register all differ. Validating on a consented business dataset is required before "
        "any operational use.",
        "- **Binary only.** Neutral reviews have no label to land on; every review is forced to "
        "one side. Aspect-based sentiment (\"delivery good, product bad\") is out of scope.",
        "- **English only.**",
        f"- **Truncation.** Reviews longer than {MAX_SEQUENCE_LENGTH} tokens are cut for the "
        "transformer.",
        "- **Probabilities are uncalibrated.** They rank well (see ROC-AUC) but should not be "
        "read as literal likelihoods without calibration.",
        "",
        "---",
        "",
        "## 7. Responsible use",
        "",
        "This system is decision support, not an autonomous decision-maker. Predictions should "
        "prioritise a human review queue, never determine a customer-facing action on their own. "
        "Low-confidence predictions and negative escalations must reach a person. Both serving "
        "surfaces return the disclaimer with every response so the caveat travels with the "
        "prediction instead of living only in this document.",
        "",
    ]
    return "\n".join(lines)


def write_final_model_config(found: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pin exactly what the serving layer should load, the way a deployment expects."""
    use_transformer = "distilbert" in found and TRANSFORMER_MODEL_DIR.exists()
    if use_transformer and "baseline" in found:
        use_transformer = found["distilbert"]["metrics"]["f1"] >= found["baseline"]["metrics"]["f1"]

    prefix = "distilbert" if use_transformer else "baseline"
    entry = found.get(prefix, {})
    config = {
        "model_name": entry.get("label", "TF-IDF + Logistic Regression"),
        "model_kind": "transformer" if use_transformer else "sklearn_pipeline",
        "model_path": (str(TRANSFORMER_MODEL_DIR.relative_to(REPORTS_DIR.parent))
                       if use_transformer
                       else str(BASELINE_MODEL_PATH.relative_to(REPORTS_DIR.parent))),
        "threshold": DECISION_THRESHOLD,
        "human_review_band": list(LOW_CONFIDENCE_BAND),
        "labels": {str(k): v for k, v in LABEL_NAMES.items()},
        "max_sequence_length": MAX_SEQUENCE_LENGTH if use_transformer else None,
        "selected_on": "F1 on the held-out IMDb test split",
        "test_metrics": {k: v for k, v in entry.get("metrics", {}).items() if k in HEADLINE},
    }
    FINAL_MODEL_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    FINAL_MODEL_CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


def main() -> None:
    found = collect()
    if not found:
        raise SystemExit(
            "No metrics found in reports/. Run `python -m src.train_baseline` first."
        )

    metrics_by_model = {entry["label"]: entry["metrics"] for entry in found.values()}
    if len(metrics_by_model) >= 1:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        plot_model_comparison(metrics_by_model, FIGURES_DIR)

    (REPORTS_DIR / "evaluation_report.md").write_text(
        build_evaluation_report(found), encoding="utf-8"
    )
    (REPORTS_DIR / "model_comparison.md").write_text(
        "# Model comparison\n\n" + comparison_table(found) + "\n", encoding="utf-8"
    )
    config = write_final_model_config(found)

    # Keep the headline results in README.md and REPORT.md in sync with the JSON.
    root = REPORTS_DIR.parent
    table = comparison_table(found)
    injected = [
        name for name, ok in (
            ("README.md", inject_block(root / "README.md", "RESULTS", table)),
            ("REPORT.md", inject_block(root / "REPORT.md", "RESULTS", table)),
        ) if ok
    ]

    print("Regenerated:")
    print("  reports/evaluation_report.md")
    print("  reports/model_comparison.md")
    print("  reports/figures/model_comparison.png")
    print("  models/final_model_config.json")
    for name in injected:
        print(f"  {name} (results block)")
    print()
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
