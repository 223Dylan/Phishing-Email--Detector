"""Project constants and defaults."""

from pathlib import Path

TEXT_COLUMN = "text"
LABEL_COLUMN = "label"

PHISHING_LABEL = "phishing"
LEGIT_LABEL = "legit"
ALLOWED_LABELS = {PHISHING_LABEL, LEGIT_LABEL}

DEFAULT_MODEL_DIR = Path("artifacts")
DEFAULT_MODEL_FILE = DEFAULT_MODEL_DIR / "phishing_detector.joblib"
