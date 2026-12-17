
import os
from pathlib import Path
from dotenv import load_dotenv


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load project .env
load_dotenv(PROJECT_ROOT / ".env")


class EvaluationConfig:

    REQUIRED_FIELDS = [
        field.strip()
        for field in os.getenv(
            "REQUIRED_FIELDS",
            "name,price,category,manufacturer"
        ).split(",")
        if field.strip()
    ]

    KAGGLE_MODEL_HANDLE = os.getenv("KAGGLE_MODEL_HANDLE")


    
    MODEL_NAME = os.getenv(
        "EVALUATION_MODEL",
        "product-extractor"
    )

    MODEL_VERSION = os.getenv(
        "EVALUATION_MODEL_VERSION",
        "1"
    )

    TEMPERATURE = float(
        os.getenv("EVALUATION_TEMPERATURE", "0.0")
    )

    MAX_NEW_TOKENS = int(
        os.getenv("EVALUATION_MAX_NEW_TOKENS", "512")
    )

    OUTPUT_DIR = PROJECT_ROOT / os.getenv(
        "EVALUATION_OUTPUT_DIR",
        "evaluation_results"
    )

    TEST_DATASET_PATH = PROJECT_ROOT / os.getenv(
        "TEST_DATASET_PATH",
        "src/data/split/test.json"
    )
