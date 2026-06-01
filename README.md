# Phishing Email Detector

Baseline phishing email classifier using a TF-IDF + Logistic Regression pipeline.

## Features

- Train from CSV email data (`text`, `label` columns by default)
- Save/load model artifacts with `joblib`
- Predict single text or batch input via CLI
- Run automated tests with `pytest`

## Project Structure

```text
src/phishing_detector/
  config.py
  preprocess.py
  model.py
  train.py
  predict.py
  cli.py
tests/
  fixtures/sample_emails.csv
  test_preprocess.py
  test_model_pipeline.py
  test_cli_integration.py
```

## Setup

```bash
python -m pip install -e .[dev]
```

## Train a Model

```bash
python -m phishing_detector.cli train --data tests/fixtures/sample_emails.csv --model-out artifacts/phishing_detector.joblib
```

You can also run:

```bash
python scripts/train_example.py
```

## Predict from a Single Email

```bash
python -m phishing_detector.cli predict --model artifacts/phishing_detector.joblib --text "Please verify your account immediately."
```

## Predict from a Text File

Create a text file with one email body per line, then run:

```bash
python -m phishing_detector.cli predict --model artifacts/phishing_detector.joblib --input-file emails.txt
```

## Test

```bash
pytest -q
```

## CSV Format

Required columns:

- `text`: raw email text
- `label`: class label (`phishing` or `legit`; `1/0` also supported)
