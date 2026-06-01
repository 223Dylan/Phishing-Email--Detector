"""Phishing email detector package."""

from .model import (
    build_pipeline,
    load_model,
    predict_labels,
    predict_probabilities,
    save_model,
    train_pipeline,
)

__all__ = [
    "build_pipeline",
    "load_model",
    "predict_labels",
    "predict_probabilities",
    "save_model",
    "train_pipeline",
]
