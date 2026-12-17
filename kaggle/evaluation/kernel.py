import os
import sys
import json
import subprocess

from pathlib import Path


# Configuration injectée automatiquement par KaggleRunner
EVALUATION_CONFIG = None

# __EVALUATION_CONFIG_PLACEHOLDER__

if "EVALUATION_CONFIG" not in globals():
    raise RuntimeError(
        "Evaluation configuration was not injected by KaggleRunner."
    )

os.environ["KAGGLE_MODEL_HANDLE"] = (
    EVALUATION_CONFIG["model_handle"]
)

version = str(EVALUATION_CONFIG["model_version"])

os.environ["EVALUATION_MODEL_VERSION"] = version
os.environ["MODEL_VERSION"] = version

os.environ["KAGGLE_EXPORT_DIR"] = (
    "/kaggle/working/kaggle_export"
)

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