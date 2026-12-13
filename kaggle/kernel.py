
import os
import sys
import subprocess
import zipfile

from pathlib import Path
from dataclasses import dataclass


# ============================================================
# 1. CONFIGURATION CLASS
# ============================================================


@dataclass
class KaggleConfig:
    """
    Centralize all Kaggle training configuration.
    """

    github_repository: str = os.getenv("GITHUB_REPOSITORY", 
                                       "https://github.com/Walidij216-tech/Enterprise-LLM-Fine-Tuning-Deployment-Platform.git")

    project_dir: Path = Path(
        os.getenv(
            "KAGGLE_PROJECT_DIR",
            "/kaggle/working/Enterprise-LLM-Fine-Tuning-Deployment-Platform"
        )
    )

    input_dir: Path = Path(
        os.getenv("KAGGLE_INPUT_DIR", "/kaggle/input")
    )

    train_filename: str = os.getenv(
        "TRAIN_FILENAME", "train.json"
    )

    validation_filename: str = os.getenv(
        "VALIDATION_FILENAME", "validation.json"
    )

    requirements_file: str = os.getenv(
        "KAGGLE_REQUIREMENTS_FILE", "requirements.txt"
    )

    train_module: str = os.getenv(
        "TRAIN_MODULE", "src.train.main"
    )


    adapter_dir: Path = Path(
    os.getenv(
        "LORA_ADAPTER_DIR",
        "/kaggle/working/phi3_product_extractor_adapter"
    )
     )

    kaggle_model_handle: str = os.getenv(
      "KAGGLE_MODEL_HANDLE",
      ""
    )

    mlflow_tracking_uri: str = os.getenv(
        "MLFLOW_TRACKING_URI",
        "sqlite:////kaggle/working/mlflow.db"
    )

    def validate(self):
        """Validate required configuration before running."""

        if not self.github_repository:
            raise RuntimeError(
                "GITHUB_REPOSITORY is missing."
            )

        if not self.project_dir.is_absolute():
            raise ValueError("KAGGLE_PROJECT_DIR must be absolute.")

        if not self.input_dir.exists():
            raise FileNotFoundError(
                f"Kaggle input directory not found: {self.input_dir}"
            )

        print("\nConfiguration:")
        print("GitHub repository:", self.github_repository)
        print("Project directory:", self.project_dir)
        print("Input directory:", self.input_dir)
        print("Training file:", self.train_filename)
        print("Validation file:", self.validation_filename)
        print("Training module:", self.train_module)

# ============================================================
# 2. TRAINING PIPELINE CLASS
# ============================================================

class KaggleTrainingPipeline:
    """
    Orchestrate the complete fine-tuning pipeline on Kaggle.

    Steps:
        1. Clone project repository.
        2. Install dependencies.
        3. Locate training and validation datasets.
        4. Configure environment variables.
        5. Run fine-tuning.
        6. Verify GGUF export.
        7. Package model outputs.
    """

    def __init__(self, config: KaggleConfig):

        self.config = config

        self.train_dataset_path = None
        self.validation_dataset_path = None

    # --------------------------------------------------------
    # Utility method
    # --------------------------------------------------------

    @staticmethod
    def run_command(command, cwd=None):
        """
        Execute a command and raise an exception on failure.
        """

        

        print("\nExecuting:", " ".join(map(str, command)), flush=True)

        result = subprocess.run(
         command,
         cwd=cwd,
         text=True,
         stdout=None,
         stderr=None,
         check=False
    )

        if result.returncode != 0:
         raise RuntimeError(
            f"Command failed with exit code {result.returncode}"
        )

        return result


    # --------------------------------------------------------
    # STEP 1: Clone project
    # --------------------------------------------------------

    
    def clone_project(self):

     print("\n[1/7] CLONING PROJECT")

     if not self.config.github_repository:
        raise RuntimeError(
            "GITHUB_REPOSITORY is not configured."
        )

     if not self.config.project_dir.exists():

        self.config.project_dir.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.run_command([
            "git",
            "clone",
            self.config.github_repository,
            str(self.config.project_dir)
        ])

     else:
        print("Project directory already exists.")


    # --------------------------------------------------------
    # STEP 2: Install dependencies
    # --------------------------------------------------------

    def install_dependencies(self):

        print("\n[2/7] INSTALLING DEPENDENCIES")

        requirements_path = (
            self.config.project_dir
            / self.config.requirements_file
        )

        if not requirements_path.exists():
            raise FileNotFoundError(
                f"Requirements file not found: {requirements_path}"
            )

        self.run_command([
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(requirements_path)
        ])

    # --------------------------------------------------------
    # STEP 3: Find datasets
    # --------------------------------------------------------

    def find_dataset_file(self, filename):
        """
        Search recursively inside Kaggle input directory.
        """

        matches = list(
            self.config.input_dir.rglob(filename)
        )

        if not matches:
            raise FileNotFoundError(
                f"Dataset not found: {filename}"
            )

        if len(matches) > 1:
            print(
                f"Warning: multiple files named {filename}. "
                f"Using the first match: {matches[0]}"
            )

        return matches[0]

    
    def load_datasets(self):

     print("\n[3/7] LOCATING DATASETS")

     # Dataset directory inside the cloned project
     split_dir = self.config.project_dir / "src" / "data" / "split"

     # Expected dataset paths
     train_file = split_dir / "train.json"
     validation_file = split_dir / "validation.json"

     # Verify files
     if not train_file.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {train_file}"
        )

     if not validation_file.exists():
        raise FileNotFoundError(
            f"Validation dataset not found: {validation_file}"
        )

     # Store dataset paths
     self.train_dataset_path = train_file
     self.validation_dataset_path = validation_file

     print("Training dataset:", self.train_dataset_path)
     print("Validation dataset:", self.validation_dataset_path)

     print("Both datasets successfully located.")


    # --------------------------------------------------------
    # STEP 4: Configure environment
    # --------------------------------------------------------

    def configure_environment(self):

     print("\n[4/7] CONFIGURING ENVIRONMENT", flush=True)

     os.environ["TRAINING_DATASET_PATH"] = str(
        self.train_dataset_path
    )

     os.environ["VALIDATION_DATASET_PATH"] = str(
        self.validation_dataset_path
    )

     os.environ["PYTHONPATH"] = str(
        self.config.project_dir
    )

     os.environ["MLFLOW_TRACKING_URI"] = (
        self.config.mlflow_tracking_uri
    )

     training_config = {
        "MODEL_NAME": "unsloth/Phi-3-mini-4k-instruct-bnb-4bit",
        "MAX_SEQ_LENGTH": "2048",
        "LOAD_IN_4BIT": "true",

        # LoRA
        "LORA_R": "64",
        "LORA_ALPHA": "128",
        "LORA_DROPOUT": "0.0",
        "LORA_TARGET_MODULES": (
            "q_proj,k_proj,v_proj,o_proj,"
            "gate_proj,up_proj,down_proj"
        ),
        "USE_GRADIENT_CHECKPOINTING": "unsloth",
        "LORA_RANDOM_STATE": "3407",
        "USE_RSLORA": "false",

        # Training
        "OUTPUT_DIR": "outputs",
        "PER_DEVICE_TRAIN_BATCH_SIZE": "1",
        "GRADIENT_ACCUMULATION_STEPS": "8",
        "NUM_TRAIN_EPOCHS": "3",
        "LEARNING_RATE": "2e-4",
        "WARMUP_STEPS": "10",
        "LOGGING_STEPS": "25",
        "WEIGHT_DECAY": "0.01",
        "SEED": "3407",
        "DATASET_NUM_PROC": "2",

        # MLflow
        "MLFLOW_EXPERIMENT_NAME": "Phi3-Fine-Tuning",
    }

     for key, value in training_config.items():
        os.environ[key] = value

     os.environ["KAGGLE_MODEL_HANDLE"] = (
        self.config.kaggle_model_handle
    )

     os.environ["LORA_ADAPTER_DIR"] = str(
        self.config.adapter_dir
    )

     os.chdir(self.config.project_dir)

     print("\nTraining configuration:")

     for key, value in training_config.items():
        print(f"{key} = {value}")

     print("Environment configured successfully.")
     """Configure environment variables for the Kaggle training process."""

     print("\n[4/7] CONFIGURING ENVIRONMENT", flush=True)

     # Project paths
     os.environ["TRAINING_DATASET_PATH"] = str(self.train_dataset_path)
     os.environ["VALIDATION_DATASET_PATH"] = str(self.validation_dataset_path)
     os.environ["GGUF_MODEL_DIR"] = str(self.config.gguf_dir)

     os.environ["MLFLOW_TRACKING_URI"] = self.config.mlflow_tracking_uri
     os.environ["PYTHONPATH"] = str(self.config.project_dir)

     # Model configuration
     training_config = {
        "MODEL_NAME": "unsloth/Phi-3-mini-4k-instruct-bnb-4bit",
        "MAX_SEQ_LENGTH": "2048",
        "LOAD_IN_4BIT": "true",

        # LoRA configuration
        "LORA_R": "64",
        "LORA_ALPHA": "128",
        "LORA_DROPOUT": "0.0",
        "LORA_TARGET_MODULES": (
            "q_proj,k_proj,v_proj,o_proj,"
            "gate_proj,up_proj,down_proj"
        ),
        "USE_GRADIENT_CHECKPOINTING": "unsloth",
        "LORA_RANDOM_STATE": "3407",
        "USE_RSLORA": "false",

        # Training configuration
        "OUTPUT_DIR": "outputs",
        "PER_DEVICE_TRAIN_BATCH_SIZE": "1",
        "GRADIENT_ACCUMULATION_STEPS": "8",
        "NUM_TRAIN_EPOCHS": "3",
        "LEARNING_RATE": "2e-4",
        "WARMUP_STEPS": "10",
        "LOGGING_STEPS": "25",
        "WEIGHT_DECAY": "0.01",
        "SEED": "3407",
        "DATASET_NUM_PROC": "2",

        # Dataset configuration
        "RANDOM_STATE": "42",
        "TRAIN_RATIO": "0.80",
        "VAL_RATIO": "0.10",
        "TEST_RATIO": "0.10",
        "SIMILARITY_THRESHOLD": "0.90",
        # MLFlow configuration
        "MLFLOW_EXPERIMENT_NAME": "Phi3-Fine-Tuning",
        "MLFLOW_TRACKING_URI": "sqlite:////kaggle/working/mlflow.db",
    }

     for key, value in training_config.items():
        os.environ[key] = value

     os.chdir(self.config.project_dir)

     print("Environment configured successfully.", flush=True)

    # Display important parameters for verification
     print("\nTraining parameters:", flush=True)

     for key, value in training_config.items():
        print(f"  {key} = {value}", flush=True)

     print("\n[4/7] CONFIGURING ENVIRONMENT")

     # Dataset paths
     os.environ["TRAINING_DATASET_PATH"] = str(
        self.train_dataset_path
    )

     os.environ["VALIDATION_DATASET_PATH"] = str(
        self.validation_dataset_path
    )

     # Training configuration
     training_config = {
    "MAX_SEQ_LENGTH": "2048",
    "LOAD_IN_4BIT": "true",
    "LEARNING_RATE": "0.0002",
    "BATCH_SIZE": "1",
    "GRADIENT_ACCUMULATION_STEPS": "8",
    "NUM_EPOCHS": "3",
    "LORA_R": "64",
    "LORA_ALPHA": "128",
}

     for key, value in training_config.items():
        os.environ[key] = value

     # MLflow
     os.environ["MLFLOW_TRACKING_URI"] = (
        self.config.mlflow_tracking_uri
    )

    # Project path
     os.environ["PYTHONPATH"] = str(
        self.config.project_dir
    )

     os.chdir(self.config.project_dir)

     print("Environment configured successfully.")

    # --------------------------------------------------------
    # STEP 5: Run fine-tuning
    # --------------------------------------------------------

    def train_model(self):

        print("\n[5/7] STARTING FINE-TUNING")

        self.run_command([
            sys.executable,
            "-m",
            self.config.train_module
        ], cwd=self.config.project_dir)

        print("Fine-tuning completed.")

    # --------------------------------------------------------
    # STEP 6: Verify model adapter
    # --------------------------------------------------------

    def verify_adapter(self):

     print("\n[6/6] VERIFYING LORA ADAPTER")

     adapter_dir = self.config.adapter_dir

     if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Adapter directory not found: {adapter_dir}"
        )

     adapter_config = adapter_dir / "adapter_config.json"

     if not adapter_config.exists():
        raise FileNotFoundError(
            "adapter_config.json was not generated."
        )

     weight_files = list(
        adapter_dir.glob("adapter_model.*")
    )

     if not weight_files:
        raise FileNotFoundError(
            "LoRA adapter weights were not generated."
        )

     print("Adapter configuration:", adapter_config)
     print("Adapter weights:", weight_files)
     print("Local adapter verification successful.")

    

    # --------------------------------------------------------
    # MAIN PIPELINE
    # --------------------------------------------------------

    def run(self):

     print("=" * 65)
     print("KAGGLE LORA FINE-TUNING PIPELINE")
     print("=" * 65)

     self.clone_project()

     self.install_dependencies()

     self.load_datasets()

     self.configure_environment()

     self.train_model()

     self.verify_adapter()

     print("\n" + "=" * 65)
     print("KAGGLE LORA PIPELINE COMPLETED SUCCESSFULLY")
     print("=" * 65)

     return {
        "adapter_dir": str(self.config.adapter_dir),
        "kaggle_model_handle": self.config.kaggle_model_handle,
        "status": "completed"
    }


# ============================================================
# 3. APPLICATION ENTRY POINT
# ============================================================


if __name__ == "__main__":

    config = KaggleConfig()

    config.validate()

    pipeline = KaggleTrainingPipeline(
        config=config
    )

    result = pipeline.run()

    print("\nPipeline result:")
    print(result)
