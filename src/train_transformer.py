"""Fine-tune DistilBERT and evaluate it against the reproducible IMDb split.

Examples
--------
python -m src.train_transformer --sample-size 5000 --epochs 2
python -m src.train_transformer --full --epochs 3 --batch-size 16
python -m src.train_transformer --offline-csv data/external/imdb_50k.csv --sample-size 5000

Outputs
-------
models/distilbert_imdb/                   fine-tuned model + tokenizer
reports/metrics_distilbert.json           held-out test metrics
reports/transformer_experiment.json       full experiment manifest
reports/figures/*_distilbert.png          confusion matrix, ROC, PR, confidence
reports/figures/training_curve.png        train/validation loss per epoch
"""

from __future__ import annotations

import argparse
import inspect
import json

import numpy as np

from src.config import (
    DEFAULT_SAMPLE_SIZE,
    EVAL_BATCH_SIZE,
    FIGURES_DIR,
    LEARNING_RATE,
    MAX_SEQUENCE_LENGTH,
    MODELS_DIR,
    NUM_EPOCHS,
    NUM_LABELS,
    RANDOM_SEED,
    REPORTS_DIR,
    TRAIN_BATCH_SIZE,
    TRANSFORMER_CHECKPOINT,
    TRANSFORMER_MODEL_DIR,
    WEIGHT_DECAY,
)
from src.data import describe, load_imdb, load_imdb_csv
from src.evaluate import evaluate_probabilities, log_experiment


def build_training_arguments(TrainingArguments, **kwargs):
    """Construct TrainingArguments across transformers versions.

    ``evaluation_strategy`` was renamed to ``eval_strategy`` in transformers 4.41.
    Filtering against the real signature keeps this script working on both the
    pinned version and whatever a marker's environment happens to have.
    """
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    if "eval_strategy" not in accepted and "evaluation_strategy" in accepted:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy", "epoch")
    return TrainingArguments(**{k: v for k, v in kwargs.items() if k in accepted})


def plot_training_curve(history: list[dict], output_dir=FIGURES_DIR):
    """Train vs validation loss per epoch - evidence of convergence, not overfitting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_points = [(h["epoch"], h["loss"]) for h in history if "loss" in h and "epoch" in h]
    eval_points = [(h["epoch"], h["eval_loss"]) for h in history if "eval_loss" in h]
    if not train_points and not eval_points:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 4))
    if train_points:
        axis.plot(*zip(*train_points), marker="o", label="Training loss")
    if eval_points:
        axis.plot(*zip(*eval_points), marker="s", label="Validation loss")
    axis.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="DistilBERT fine-tuning curve")
    axis.legend()
    figure.tight_layout()
    path = output_dir / "training_curve.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=TRAIN_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--max-length", type=int, default=MAX_SEQUENCE_LENGTH)
    parser.add_argument("--checkpoint", type=str, default=TRANSFORMER_CHECKPOINT)
    parser.add_argument("--offline-csv", type=str, default=None,
                        help="Path to the local IMDb 50k CSV; use when the Hugging Face Hub is unreachable")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
            Trainer, TrainingArguments,
        )
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError("Install requirements.txt before training DistilBERT.") from exc

    sample_size = None if args.full else args.sample_size
    splits = (load_imdb_csv(args.offline_csv, sample_size, args.seed)
              if args.offline_csv else load_imdb(sample_size, args.seed))
    summary = describe(splits)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    encoded = {
        name: Dataset.from_pandas(frame[["text", "label"]], preserve_index=False)
        .map(tokenize, batched=True)
        for name, frame in splits.items() if not name.startswith("_")
    }

    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint, num_labels=NUM_LABELS,
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1},
    )

    training_args = build_training_arguments(
        TrainingArguments,
        output_dir=str(MODELS_DIR / "transformer_training"),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        num_train_epochs=args.epochs,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        seed=args.seed,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=encoded["train"], eval_dataset=encoded["validation"],
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    trainer.train()

    import time
    start = time.perf_counter()
    prediction = trainer.predict(encoded["test"])
    elapsed = time.perf_counter() - start

    logits = torch.tensor(np.asarray(prediction.predictions))
    probabilities = torch.softmax(logits, dim=1).numpy()[:, 1]

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = evaluate_probabilities(
        splits["test"]["label"], probabilities, REPORTS_DIR, "distilbert",
        latency_seconds=elapsed, texts=splits["test"]["text"].tolist(),
    )

    history = [h for h in trainer.state.log_history if isinstance(h, dict)]
    plot_training_curve(history)

    TRANSFORMER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(TRANSFORMER_MODEL_DIR))
    tokenizer.save_pretrained(str(TRANSFORMER_MODEL_DIR))

    experiment = {
        "model": f"{args.checkpoint} fine-tuned for binary sentiment",
        "model_family": "transformer",
        "data_source": summary.source,
        "dataset_summary": summary.as_dict(),
        "hyperparameters": {
            "checkpoint": args.checkpoint, "epochs": args.epochs,
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "max_length": args.max_length, "weight_decay": WEIGHT_DECAY, "seed": args.seed,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        },
        "training_history": history,
        "test_metrics": {k: v for k, v in metrics.items()
                         if k not in {"per_class", "confusion_matrix"}},
        "confusion_matrix": metrics["confusion_matrix"],
        "artifact": str(TRANSFORMER_MODEL_DIR.name),
    }
    (REPORTS_DIR / "transformer_experiment.json").write_text(
        json.dumps(experiment, indent=2, default=str), encoding="utf-8"
    )
    log_experiment({"stage": "train", **{k: experiment[k] for k in
                                         ("model", "data_source", "hyperparameters", "test_metrics")}})
    print(json.dumps(experiment["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
