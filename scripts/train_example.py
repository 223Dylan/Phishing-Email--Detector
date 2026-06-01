"""Small helper to train a model from bundled test fixture data."""

from pathlib import Path

from phishing_detector.train import train_from_csv


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_file = project_root / "tests" / "fixtures" / "sample_emails.csv"
    model_out = project_root / "artifacts" / "phishing_detector.joblib"
    saved_path = train_from_csv(csv_path=data_file, model_output_path=model_out)
    print(f"Model saved to: {saved_path}")


if __name__ == "__main__":
    main()
