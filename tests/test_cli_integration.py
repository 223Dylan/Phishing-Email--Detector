import json
import os
import subprocess
import sys
from pathlib import Path


def _env_with_pythonpath(project_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    src_path = str(project_root / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src_path if not existing else f"{src_path}{os.pathsep}{existing}"
    return env


def test_cli_train_and_predict(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    fixture_data = project_root / "tests" / "fixtures" / "sample_emails.csv"
    model_path = tmp_path / "model.joblib"
    env = _env_with_pythonpath(project_root)

    train_cmd = [
        sys.executable,
        "-m",
        "phishing_detector.cli",
        "train",
        "--data",
        str(fixture_data),
        "--model-out",
        str(model_path),
    ]
    train_proc = subprocess.run(
        train_cmd,
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert train_proc.returncode == 0, train_proc.stderr
    assert model_path.exists()

    predict_cmd = [
        sys.executable,
        "-m",
        "phishing_detector.cli",
        "predict",
        "--model",
        str(model_path),
        "--text",
        "Please verify your account to avoid suspension.",
    ]
    predict_proc = subprocess.run(
        predict_cmd,
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert predict_proc.returncode == 0, predict_proc.stderr

    payload = json.loads(predict_proc.stdout)
    assert payload["label"] in {"phishing", "legit"}
    assert 0.0 <= payload["phishing_probability"] <= 1.0
