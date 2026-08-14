"""Dataset loading, validation, cleaning, and reproducible sampling utilities.

Two data paths are supported and both produce the same contract
(`{"train": df, "validation": df, "test": df}` with `text` / `label` columns):

1. ``load_imdb``     - streams ``stanfordnlp/imdb`` from Hugging Face Datasets.
                       This is the primary, documented path.
2. ``load_imdb_csv`` - reads the identical 50,000-review IMDb corpus from a local
                       CSV. Used when the training machine has no access to the
                       Hugging Face Hub, and for fully offline reproduction.

Both paths remove exact duplicate reviews before splitting. Duplicates are a
real leakage risk: the same review appearing in train and test inflates every
headline metric.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DROP_DUPLICATES,
    OFFLINE_CSV_PATH,
    RANDOM_SEED,
    VALIDATION_FRACTION,
)

_HTML_BREAK = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)


@dataclass(frozen=True)
class DatasetSummary:
    """Split sizes and class balance, recorded in every experiment manifest."""

    train_rows: int
    validation_rows: int
    test_rows: int
    negative_share_train: float
    positive_share_train: float
    duplicates_removed: int = 0
    source: str = "unspecified"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_frame(frame: pd.DataFrame, split_name: str) -> None:
    """Fail early when a labelled review split does not meet the project contract."""
    required = {"text", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{split_name}: missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{split_name}: split is empty")
    if frame["text"].isna().any() or (frame["text"].astype(str).str.strip() == "").any():
        raise ValueError(f"{split_name}: text contains missing or empty reviews")
    labels = set(pd.unique(frame["label"]))
    if not labels.issubset({0, 1}):
        raise ValueError(
            f"{split_name}: labels must be 0 (negative) or 1 (positive), found {sorted(labels)}"
        )


def clean_text(value: str) -> str:
    """Strip the HTML line breaks that IMDb reviews carry and squeeze whitespace."""
    return re.sub(r"\s+", " ", _HTML_BREAK.sub(" ", str(value))).strip()


def _prepare(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Clean text and drop exact duplicates. Returns the frame and the drop count."""
    frame = frame.copy()
    frame["text"] = frame["text"].map(clean_text)
    before = len(frame)
    if DROP_DUPLICATES:
        frame = frame.drop_duplicates(subset="text").reset_index(drop=True)
    return frame, before - len(frame)


def _stratified_sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n >= len(frame):
        return frame.reset_index(drop=True)
    sampled, _ = train_test_split(frame, train_size=n, random_state=seed, stratify=frame["label"])
    return sampled.reset_index(drop=True)


def _split(
    train: pd.DataFrame, test: pd.DataFrame, seed: int
) -> dict[str, pd.DataFrame]:
    validate_frame(train, "train")
    validate_frame(test, "test")
    train_frame, validation = train_test_split(
        train, test_size=VALIDATION_FRACTION, random_state=seed, stratify=train["label"]
    )
    return {
        "train": train_frame.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_imdb(sample_size: int | None = None, seed: int = RANDOM_SEED) -> dict[str, pd.DataFrame]:
    """Load IMDb from Hugging Face and make a reproducible stratified split."""
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError("Install requirements.txt before loading IMDb.") from exc

    dataset: Any = load_dataset("stanfordnlp/imdb")
    train = dataset["train"].to_pandas()[["text", "label"]]
    test = dataset["test"].to_pandas()[["text", "label"]]

    train, dropped_train = _prepare(train)
    test, dropped_test = _prepare(test)
    if sample_size:
        if sample_size < 100:
            raise ValueError("sample_size must be at least 100 for stratified evaluation")
        train = _stratified_sample(train, sample_size, seed)
        test = _stratified_sample(test, min(sample_size, len(test)), seed)

    splits = _split(train, test, seed)
    splits["_meta"] = pd.DataFrame(
        [{"duplicates_removed": dropped_train + dropped_test,
          "source": "stanfordnlp/imdb via Hugging Face Datasets"}]
    )
    return splits


def load_imdb_csv(
    path: str | Path = OFFLINE_CSV_PATH,
    sample_size: int | None = None,
    seed: int = RANDOM_SEED,
) -> dict[str, pd.DataFrame]:
    """Load the same 50,000-review IMDb corpus from a local CSV (offline path).

    The CSV holds all 50,000 reviews in one table, so the canonical 25k/25k
    train/test division is rebuilt here with a seeded stratified split before the
    validation split is carved out of train. Class balance is preserved exactly.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No IMDb CSV at {path}. Download the 50k IMDb review CSV or use load_imdb()."
        )
    frame = pd.read_csv(path)
    if {"review", "sentiment"}.issubset(frame.columns):
        frame = frame.rename(columns={"review": "text", "sentiment": "label"})
    if not pd.api.types.is_numeric_dtype(frame["label"]):
        frame["label"] = (
            frame["label"].astype("string").str.strip().str.lower()
            .map({"negative": 0, "positive": 1})
        )
    frame = frame[["text", "label"]].dropna()
    frame["label"] = frame["label"].astype(int)

    frame, dropped = _prepare(frame)
    validate_frame(frame, "imdb_csv")

    train, test = train_test_split(
        frame, test_size=0.5, random_state=seed, stratify=frame["label"]
    )
    if sample_size:
        if sample_size < 100:
            raise ValueError("sample_size must be at least 100 for stratified evaluation")
        train = _stratified_sample(train, sample_size, seed)
        test = _stratified_sample(test, min(sample_size, len(test)), seed)

    splits = _split(train.reset_index(drop=True), test.reset_index(drop=True), seed)
    splits["_meta"] = pd.DataFrame(
        [{"duplicates_removed": dropped, "source": f"local IMDb 50k CSV ({path.name})"}]
    )
    return splits


def load_sample_data(path: str) -> dict[str, pd.DataFrame]:
    """Load the tiny checked-in demo set for smoke tests; never for final metrics."""
    frame = pd.read_csv(path)
    validate_frame(frame, "sample")
    train, test = train_test_split(frame, test_size=0.25, random_state=RANDOM_SEED,
                                   stratify=frame["label"])
    train, validation = train_test_split(train, test_size=0.25, random_state=RANDOM_SEED,
                                         stratify=train["label"])
    return {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
        "_meta": pd.DataFrame([{"duplicates_removed": 0,
                                "source": "checked-in smoke-test sample (not IMDb)"}]),
    }


def frames(splits: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Return only the three labelled splits, dropping the metadata entry."""
    return {name: frame for name, frame in splits.items() if not name.startswith("_")}


def describe(splits: dict[str, pd.DataFrame]) -> DatasetSummary:
    """Summarise split sizes and class balance for the experiment manifest."""
    train = splits["train"]
    meta = splits.get("_meta")
    duplicates = int(meta["duplicates_removed"].iloc[0]) if meta is not None else 0
    source = str(meta["source"].iloc[0]) if meta is not None else "unspecified"
    return DatasetSummary(
        train_rows=len(train),
        validation_rows=len(splits["validation"]),
        test_rows=len(splits["test"]),
        negative_share_train=round(float((train["label"] == 0).mean()), 4),
        positive_share_train=round(float((train["label"] == 1).mean()), 4),
        duplicates_removed=duplicates,
        source=source,
    )
