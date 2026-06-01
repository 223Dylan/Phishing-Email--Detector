"""Prediction workflow utilities."""

from __future__ import annotations

from pathlib import Path

from .model import load_model, predict_labels, predict_probabilities


def predict_texts(model_path: Path | str, texts: list[str]) -> list[dict[str, object]]:
    """Predict labels and phishing probabilities for many emails."""
    if not texts:
        return []

    model = load_model(model_path)
    labels = predict_labels(model, texts)
    probabilities = predict_probabilities(model, texts)

    results: list[dict[str, object]] = []
    for text, label, probability in zip(texts, labels, probabilities):
        results.append(
            {
                "text": text,
                "label": label,
                "phishing_probability": round(probability, 6),
            }
        )
    return results


def predict_single(model_path: Path | str, text: str) -> dict[str, object]:
    """Predict a single email text sample."""
    results = predict_texts(model_path=model_path, texts=[text])
    return results[0]
