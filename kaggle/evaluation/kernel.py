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

os.environ["TEST_DATASET_PATH"] = (
    "src/data/split/test.json"
)

os.environ["KAGGLE_EXPORT_DIR"] = (
    "/kaggle/working/kaggle_export"
)

# --------------------------------------------------------
# Clone project repository
# --------------------------------------------------------

project_dir = Path(
    "/kaggle/working/Enterprise-LLM-Fine-Tuning-Deployment-Platform"
)

repo_url = (
    "https://github.com/Walidij216-tech/"
    "Enterprise-LLM-Fine-Tuning-Deployment-Platform.git"
)

if not project_dir.exists():

    print("Cloning project repository...")

    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            repo_url,
            str(project_dir)
        ],
        check=True
    )

else:
    print("Project repository already exists.")

# --------------------------------------------------------
# Move to project directory
# --------------------------------------------------------

os.chdir(project_dir)

print(f"Project directory: {Path.cwd()}")

# --------------------------------------------------------
# Install evaluation dependencies
# --------------------------------------------------------

print("Installing evaluation dependencies...")

subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "mlflow",
        "python-dotenv"
    ],
    check=True
)

print("Evaluation dependencies installed.")

subprocess.run(
    [
        sys.executable,
        "-m",
        "src.evaluation.main"
    ],
    cwd=project_dir,
    check=True
)