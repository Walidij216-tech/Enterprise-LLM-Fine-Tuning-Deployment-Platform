import os
import sys
import json
import subprocess

from pathlib import Path

# Configuration transmise par KaggleRunner
config_path = Path(__file__).resolve().parent / "evaluation_config.json"

if not config_path.is_file():
    raise FileNotFoundError(
        f"Evaluation configuration not found: {config_path}"
    )

with open(config_path, "r", encoding="utf-8") as file:
    config = json.load(file)

os.environ["KAGGLE_MODEL_HANDLE"] = config["model_handle"]
os.environ["KAGGLE_MODEL_VERSION"] = str(config["model_version"])

os.environ["KAGGLE_EXPORT_DIR"] = (
    "/kaggle/working/kaggle_export"
)

# Le projet doit avoir été cloné et les dépendances installées
project_dir = Path(
    "/kaggle/working/Enterprise-LLM-Fine-Tuning-Deployment-Platform"
)

os.chdir(project_dir)

subprocess.run(
    [
        sys.executable,
        "-m",
        "src.evaluation.main"
    ],
    cwd=project_dir,
    check=True
)
