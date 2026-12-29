
import os
from pathlib import Path
from dotenv import load_dotenv


# ------------------------------------------------------------
# PROJECT ROOT
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load project .env without overwriting existing environment
# variables (important for Colab configuration).
load_dotenv(PROJECT_ROOT / ".env", override=False)


# ------------------------------------------------------------
# PATH RESOLUTION
# ------------------------------------------------------------

def resolve_project_path(env_variable, default_value):

    path = Path(
        os.getenv(env_variable, default_value)
    ).expanduser()

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


# ------------------------------------------------------------
# EVALUATION CONFIGURATION
# ------------------------------------------------------------

class EvaluationConfig:

    # Required extraction fields
    REQUIRED_FIELDS = [
        field.strip()
        for field in os.getenv(
            "REQUIRED_FIELDS",
            "name,price,category,manufacturer"
        ).split(",")
        if field.strip()
    ]

    # Kaggle Model information
    KAGGLE_MODEL_HANDLE = os.getenv(
        "KAGGLE_MODEL_HANDLE"
    )

    KAGGLE_MODEL_VERSION = os.getenv(
        "KAGGLE_MODEL_VERSION"
    )

    # Optional local adapter directory
    # If provided, ModelEvaluator loads the adapter locally.
    ADAPTER_PATH = os.getenv(
        "EVALUATION_ADAPTER_PATH"
    )

    # Model information
    MODEL_NAME = os.getenv(
        "EVALUATION_MODEL",
        "product-extractor"
    )

    BASE_MODEL_NAME = os.getenv(
        "MODEL_NAME",
        "unsloth/Phi-3-mini-4k-instruct-bnb-4bit"
    )

    MAX_SEQ_LENGTH = int(
        os.getenv("MAX_SEQ_LENGTH", "2048")
    )

    LOAD_IN_4BIT = (
        os.getenv("LOAD_IN_4BIT", "true")
        .strip()
        .lower() == "true"
    )

    # Generation configuration
    TEMPERATURE = float(
        os.getenv(
            "EVALUATION_TEMPERATURE",
            os.getenv("TEMPERATURE", "0.0")
        )
    )

    MAX_NEW_TOKENS = int(
        os.getenv(
            "EVALUATION_MAX_NEW_TOKENS",
            os.getenv("MAX_NEW_TOKENS", "512")
        )
    )

    # Evaluation output directory
    OUTPUT_DIR = resolve_project_path(
        "EVALUATION_OUTPUT_DIR",
        "evaluation_results"
    )

    # Test dataset
    TEST_DATASET_PATH = resolve_project_path(
        "TEST_DATASET_PATH",
        "src/data/split/test.json"
    )
