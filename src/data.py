"""Dataset loading, validation, and reproducible sampling utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DatasetSummary:
    train_rows: int
    validation_rows: int
    test_rows: int
    negative_share_train: float
    positive_share_train: float


def validate_frame(frame: pd.DataFrame, split_name: str) -> None:
    """Fail early when a labelled review split does not meet the project contract."""
    required = {"text", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{split_name}: missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{split_name}: split is empty")
    if frame["text"].isna().any() or (frame["text"].str.strip() == "").any():
        raise ValueError(f"{split_name}: text contains missing or empty reviews")
    labels = set(frame["label"].unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"{split_name}: labels must be 0 (negative) or 1 (positive), found {labels}")


def load_imdb(sample_size: int | None = None, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Load IMDb and make a reproducible stratified validation split."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Install requirements.txt before loading IMDb.") from exc
    dataset: Any = load_dataset("stanfordnlp/imdb")
    train = dataset["train"].to_pandas()[["text", "label"]]
    test = dataset["test"].to_pandas()[["text", "label"]]
    if sample_size:
        if sample_size < 100:
            raise ValueError("sample_size must be at least 100 for stratified evaluation")
        train = _stratified_sample(train, sample_size, seed)
        test = _stratified_sample(test, min(sample_size, len(test)), seed)
    validate_frame(train, "train")
    validate_frame(test, "test")
    train_frame, validation = train_test_split(
        train, test_size=0.2, random_state=seed, stratify=train["label"]
    )
    return {"train": train_frame.reset_index(drop=True), "validation": validation.reset_index(drop=True),
            "test": test.reset_index(drop=True)}


def load_sample_data(path: str) -> dict[str, pd.DataFrame]:
    """Load the tiny checked-in demo set for smoke tests; not final metrics."""
    frame = pd.read_csv(path)
    validate_frame(frame, "sample")
    train, test = train_test_split(frame, test_size=0.25, random_state=42, stratify=frame["label"])
    train, validation = train_test_split(train, test_size=0.25, random_state=42, stratify=train["label"])
    return {"train": train, "validation": validation, "test": test}


def describe(splits: dict[str, pd.DataFrame]) -> DatasetSummary:
    train = splits["train"]
    return DatasetSummary(len(train), len(splits["validation"]), len(splits["test"]),
                          float((train["label"] == 0).mean()), float((train["label"] == 1).mean()))


def _stratified_sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n >= len(frame):
        return frame
    sampled, _ = train_test_split(frame, train_size=n, random_state=seed, stratify=frame["label"])
    return sampled.reset_index(drop=True)
