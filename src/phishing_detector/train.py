"""Training workflow utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import (
    DEFAULT_MODEL_FILE,
    LABEL_COLUMN,
    LEGIT_LABEL,
    PHISHING_LABEL,
    TEXT_COLUMN,
)
from .model import save_model, train_pipeline


def normalize_label(value: object) -> str:
    """Normalize input labels to `phishing` / `legit`."""
    raw = str(value).strip().lower()
    if raw in {"1", "true", "yes", "phishing", "spam", "malicious"}:
        return PHISHING_LABEL
    if raw in {"0", "false", "no", "legit", "ham", "safe", "benign"}:
        return LEGIT_LABEL
    raise ValueError(
        f"Unsupported label value: {value!r}. Use phishing/legit (or 1/0)."
    )


def load_training_data(
    csv_path: Path | str,
    text_column: str = TEXT_COLUMN,
    label_column: str = LABEL_COLUMN,
) -> tuple[list[str], list[str]]:
    """Load and validate training data from CSV."""
    frame = pd.read_csv(csv_path)
    missing = {text_column, label_column} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")

    subset = frame[[text_column, label_column]].dropna()
    if subset.empty:
        raise ValueError("No usable rows found after removing null values.")

    texts = [str(v) for v in subset[text_column].tolist()]
    labels = [normalize_label(v) for v in subset[label_column].tolist()]
    return texts, labels


def train_from_csv(
    csv_path: Path | str,
    model_output_path: Path | str = DEFAULT_MODEL_FILE,
    text_column: str = TEXT_COLUMN,
    label_column: str = LABEL_COLUMN,
) -> Path:
    """Train a pipeline from CSV data and save the model."""
    texts, labels = load_training_data(
        csv_path=csv_path,
        text_column=text_column,
        label_column=label_column,
    )
    model = train_pipeline(texts=texts, labels=labels)
    return save_model(model, model_output_path)
