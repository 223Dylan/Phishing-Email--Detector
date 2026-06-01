from pathlib import Path

from phishing_detector.config import LEGIT_LABEL, PHISHING_LABEL
from phishing_detector.model import (
    load_model,
    predict_labels,
    predict_probabilities,
    train_pipeline,
)
from phishing_detector.train import load_training_data, train_from_csv


def test_train_pipeline_predicts_and_outputs_probabilities() -> None:
    texts = [
        "verify your account immediately",
        "meeting moved to tomorrow",
        "confirm payment credentials now",
        "please review sprint notes",
    ]
    labels = [PHISHING_LABEL, LEGIT_LABEL, PHISHING_LABEL, LEGIT_LABEL]

    model = train_pipeline(texts=texts, labels=labels)
    predicted = predict_labels(model, texts)
    proba = predict_probabilities(model, texts)

    assert len(predicted) == len(texts)
    assert len(proba) == len(texts)
    assert all(0.0 <= p <= 1.0 for p in proba)


def test_train_from_csv_saves_loadable_model(tmp_path: Path) -> None:
    fixture = Path("tests/fixtures/sample_emails.csv")
    model_path = tmp_path / "detector.joblib"

    output = train_from_csv(csv_path=fixture, model_output_path=model_path)
    loaded_model = load_model(output)
    predictions = predict_labels(
        loaded_model, ["click here to confirm your bank login"]
    )

    assert output.exists()
    assert predictions[0] in {PHISHING_LABEL, LEGIT_LABEL}


def test_load_training_data_normalizes_labels(tmp_path: Path) -> None:
    csv_path = tmp_path / "train.csv"
    csv_path.write_text(
        "text,label\n"
        "Reset password now,1\n"
        "Weekly standup notes,0\n",
        encoding="utf-8",
    )

    texts, labels = load_training_data(csv_path)

    assert texts == ["Reset password now", "Weekly standup notes"]
    assert labels == [PHISHING_LABEL, LEGIT_LABEL]
