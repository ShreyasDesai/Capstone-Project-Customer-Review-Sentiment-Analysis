"""Data contract tests: the pipeline must refuse bad data rather than degrade quietly."""

import pandas as pd
import pytest

from src.data import clean_text, describe, load_sample_data, validate_frame


def _frame(**overrides) -> pd.DataFrame:
    data = {"text": ["a good review", "a bad review"], "label": [1, 0]}
    data.update(overrides)
    return pd.DataFrame(data)


def test_valid_frame_passes():
    validate_frame(_frame(), "train")


def test_missing_column_is_rejected():
    with pytest.raises(ValueError, match="missing required columns"):
        validate_frame(pd.DataFrame({"text": ["hi"]}), "train")


def test_empty_split_is_rejected():
    with pytest.raises(ValueError, match="split is empty"):
        validate_frame(pd.DataFrame({"text": [], "label": []}), "train")


def test_blank_review_is_rejected():
    with pytest.raises(ValueError, match="missing or empty"):
        validate_frame(_frame(text=["   ", "ok"]), "train")


def test_out_of_range_label_is_rejected():
    with pytest.raises(ValueError, match="labels must be"):
        validate_frame(_frame(label=[1, 2]), "train")


def test_clean_text_strips_html_breaks_and_whitespace():
    assert clean_text("Great film.<br /><br />Loved   it.") == "Great film. Loved it."


def test_sample_data_splits_are_disjoint_and_described():
    splits = load_sample_data("data/sample_reviews.csv")
    train, validation, test = splits["train"], splits["validation"], splits["test"]
    assert set(train["text"]).isdisjoint(test["text"])
    assert set(validation["text"]).isdisjoint(test["text"])
    summary = describe(splits)
    assert summary.train_rows == len(train)
    assert 0 < summary.positive_share_train < 1
