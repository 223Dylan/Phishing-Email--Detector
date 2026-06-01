"""Model pipeline creation, training, persistence, and inference helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import PHISHING_LABEL
from .preprocess import normalize_text


def build_pipeline(max_features: int = 5000) -> Pipeline:
    """Build the baseline TF-IDF + Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            (
                "vectorizer",
                TfidfVectorizer(
                    preprocessor=normalize_text,
                    ngram_range=(1, 2),
                    max_features=max_features,
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )


def train_pipeline(texts: Iterable[str], labels: Iterable[str]) -> Pipeline:
    """Fit a new phishing detector pipeline and return it."""
    pipeline = build_pipeline()
    pipeline.fit(list(texts), list(labels))
    return pipeline


def save_model(model: Pipeline, output_path: Path | str) -> Path:
    """Persist a trained model to disk."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    return output


def load_model(model_path: Path | str) -> Pipeline:
    """Load a persisted pipeline from disk."""
    return joblib.load(Path(model_path))


def predict_labels(model: Pipeline, texts: Iterable[str]) -> list[str]:
    """Predict phishing/legit labels for email text samples."""
    predictions = model.predict(list(texts))
    return [str(label) for label in predictions]


def predict_probabilities(model: Pipeline, texts: Iterable[str]) -> list[float]:
    """Return phishing probability scores for each text sample."""
    classifier = model.named_steps["classifier"]
    class_labels = list(classifier.classes_)
    phishing_index = class_labels.index(PHISHING_LABEL)
    proba = model.predict_proba(list(texts))
    return [float(row[phishing_index]) for row in proba]
