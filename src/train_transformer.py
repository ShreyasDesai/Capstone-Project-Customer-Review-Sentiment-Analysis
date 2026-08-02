"""Fine-tune DistilBERT and evaluate it against the reproducible IMDb split."""

from __future__ import annotations

import argparse
import json

from src.config import MODELS_DIR, REPORTS_DIR
from src.data import describe, load_imdb
from src.evaluate import evaluate_probabilities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=5_000, help="IMDb examples per split; omit with --full")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        import torch
        from datasets import Dataset
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                                  Trainer, TrainingArguments)
    except ImportError as exc:
        raise ImportError("Install requirements.txt before training DistilBERT.") from exc
    splits = load_imdb(None if args.full else args.sample_size, args.seed)
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    def tokenize(batch: dict[str, list[str]]) -> dict[str, list[int]]:
        return tokenizer(batch["text"], truncation=True, max_length=256)
    encoded = {name: Dataset.from_pandas(frame, preserve_index=False).map(tokenize, batched=True)
               for name, frame in splits.items()}
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    output_dir = MODELS_DIR / "transformer_training"
    training_args = TrainingArguments(
        output_dir=str(output_dir), learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs, weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="eval_loss", seed=args.seed,
        report_to="none", fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=encoded["train"],
                      eval_dataset=encoded["validation"], processing_class=tokenizer,
                      data_collator=DataCollatorWithPadding(tokenizer=tokenizer))
    trainer.train()
    prediction = trainer.predict(encoded["test"])
    probabilities = torch.softmax(torch.tensor(prediction.predictions), dim=1).numpy()[:, 1]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = evaluate_probabilities(splits["test"]["label"], probabilities, REPORTS_DIR, "distilbert")
    final_dir = MODELS_DIR / "distilbert_imdb"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    experiment = {"model": "distilbert-base-uncased fine-tuned for binary sentiment",
                  "data_source": "stanfordnlp/imdb via Hugging Face Datasets",
                  "configuration": {"epochs": args.epochs, "batch_size": args.batch_size,
                                    "learning_rate": args.learning_rate, "max_length": 256, "seed": args.seed},
                  "dataset_summary": describe(splits).__dict__, "test_metrics": metrics, "artifact": str(final_dir)}
    (REPORTS_DIR / "transformer_experiment.json").write_text(json.dumps(experiment, indent=2), encoding="utf-8")
    print(json.dumps(experiment, indent=2))


if __name__ == "__main__":
    main()
