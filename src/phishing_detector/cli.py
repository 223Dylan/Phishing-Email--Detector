"""Command line interface for model training and prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import DEFAULT_MODEL_FILE, LABEL_COLUMN, TEXT_COLUMN
from .predict import predict_single, predict_texts
from .train import train_from_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phishing-detector")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train model from CSV data.")
    train_parser.add_argument("--data", required=True, help="Path to training CSV.")
    train_parser.add_argument(
        "--model-out",
        default=str(DEFAULT_MODEL_FILE),
        help="Output path for trained model.",
    )
    train_parser.add_argument(
        "--text-column",
        default=TEXT_COLUMN,
        help=f"CSV column containing text (default: {TEXT_COLUMN}).",
    )
    train_parser.add_argument(
        "--label-column",
        default=LABEL_COLUMN,
        help=f"CSV column containing labels (default: {LABEL_COLUMN}).",
    )

    predict_parser = subparsers.add_parser("predict", help="Predict on email text.")
    predict_parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_FILE),
        help="Path to saved model file.",
    )
    predict_group = predict_parser.add_mutually_exclusive_group(required=True)
    predict_group.add_argument("--text", help="Single email text to classify.")
    predict_group.add_argument(
        "--input-file",
        help="Path to newline-delimited file of email texts.",
    )

    return parser


def _read_input_file(path: str) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        output_path = train_from_csv(
            csv_path=args.data,
            model_output_path=args.model_out,
            text_column=args.text_column,
            label_column=args.label_column,
        )
        print(f"Model trained and saved to: {output_path}")
        return

    if args.command == "predict":
        if args.text:
            result = predict_single(model_path=args.model, text=args.text)
            print(json.dumps(result, indent=2))
            return

        texts = _read_input_file(args.input_file)
        results = predict_texts(model_path=args.model, texts=texts)
        print(json.dumps(results, indent=2))
        return


if __name__ == "__main__":
    main()
