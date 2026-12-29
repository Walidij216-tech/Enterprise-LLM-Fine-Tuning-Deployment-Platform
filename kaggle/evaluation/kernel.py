
import os
import sys
import subprocess
import shutil
from pathlib import Path
from dataclasses import dataclass


# ============================================================
# 1. CONFIGURATION CLASS
# ============================================================

@dataclass
class KaggleEvaluationConfig:
    """
    Centralize all Kaggle evaluation configuration.
    """

    github_repository: str = os.getenv(
        "GITHUB_REPOSITORY",
        "https://github.com/Walidij216-tech/Enterprise-LLM-Fine-Tuning-Deployment-Platform.git"
    )

    project_dir: Path = Path(
        os.getenv(
            "KAGGLE_PROJECT_DIR",
            "/kaggle/working/Enterprise-LLM-Fine-Tuning-Deployment-Platform"
        )
    )

    requirements_file: str = os.getenv(
        "KAGGLE_REQUIREMENTS_FILE",
        "requirements.txt"
    )

    evaluation_module: str = os.getenv(
        "EVALUATION_MODULE",
        "src.evaluation.main"
    )

    test_filename: str = os.getenv(
        "TEST_FILENAME",
        "test.json"
    )

    test_dataset_path: str = os.getenv(
        "TEST_DATASET_PATH",
        "src/data/split/test.json"
    )

    export_dir: Path = Path(
        os.getenv(
            "EVALUATION_OUTPUT_DIR",
            "/kaggle/working/kaggle_export"
        )
    )

    mlflow_tracking_uri: str = os.getenv(
        "MLFLOW_TRACKING_URI",
        "sqlite:////kaggle/working/mlflow.db"
    )

    # Configuration injectée automatiquement par KaggleRunner
    evaluation_config: dict = None

    kaggle_model_handle: str = os.getenv(
    "KAGGLE_MODEL_HANDLE"
)

    kaggle_model_version: str = os.getenv(
    "KAGGLE_MODEL_VERSION"
)

    def validate(self):
        """Validate required evaluation configuration."""

        if not self.github_repository:
            raise RuntimeError(
                "GITHUB_REPOSITORY is missing."
            )

        if self.evaluation_config is None:
            raise RuntimeError(
                "Evaluation configuration was not injected by KaggleRunner."
            )

        if not self.evaluation_config.get("model_handle"):
            raise ValueError(
                "Kaggle model handle is missing."
            )

        if not self.evaluation_config.get("model_version"):
            raise ValueError(
                "Kaggle model version is missing."
            )

        if not self.project_dir.is_absolute():
            raise ValueError(
                "KAGGLE_PROJECT_DIR must be absolute."
            )

        print("\nEvaluation configuration:")
        print("GitHub repository:", self.github_repository)
        print("Project directory:", self.project_dir)
        print(
            "Model handle:",
            self.evaluation_config["model_handle"]
        )
        print(
            "Model version:",
            self.evaluation_config["model_version"]
        )
        print("Test dataset:", self.test_dataset_path)
        print("Evaluation module:", self.evaluation_module)


# ============================================================
# 2. EVALUATION PIPELINE CLASS
# ============================================================

class KaggleEvaluationPipeline:
    """
    Orchestrate the complete model evaluation pipeline on Kaggle.

    Steps:
        1. Clone project repository.
        2. Install dependencies.
        3. Locate test dataset.
        4. Configure environment.
        5. Run model evaluation.
        6. Verify evaluation outputs.
    """

    def __init__(self, config: KaggleEvaluationConfig):

        self.config = config
        self.test_dataset_path = None

    # --------------------------------------------------------
    # Utility method
    # --------------------------------------------------------

    @staticmethod

    def run_command(command, cwd=None):

      print("\n" + "=" * 70, flush=True)
      print("EXECUTING SUBPROCESS", flush=True)
      print("COMMAND:", command, flush=True)
      print("CWD:", cwd, flush=True)
      print("=" * 70, flush=True)

      result = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        env={**os.environ, "PYTHONUNBUFFERED": "1"}
    )

      print("\nRETURN CODE:", result.returncode, flush=True)

      print("\n[STDOUT]")
      print(repr(result.stdout), flush=True)

      print("\n[STDERR]")
      print(repr(result.stderr), flush=True)

      if result.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {result.returncode}"
        )

      return result

    # --------------------------------------------------------
    # STEP 1: Clone project
    # --------------------------------------------------------

    def clone_project(self):

        print("\n[1/6] CLONING PROJECT")

        if not self.config.project_dir.exists():

            self.config.project_dir.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            self.run_command([
                "git",
                "clone",
                "--depth",
                "1",
                self.config.github_repository,
                str(self.config.project_dir)
            ])

        else:
            print("Project directory already exists.")

    # --------------------------------------------------------
    # STEP 2: Install dependencies
    # --------------------------------------------------------

    def install_dependencies(self):

        print("\n[2/6] INSTALLING DEPENDENCIES")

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
    # STEP 3: Locate test dataset
    # --------------------------------------------------------

    def load_test_dataset(self):

        print("\n[3/6] LOCATING TEST DATASET")

        dataset_path = Path(
            self.config.test_dataset_path
        )

        if not dataset_path.is_absolute():
            dataset_path = (
                self.config.project_dir / dataset_path
            )

        if not dataset_path.is_file():
            raise FileNotFoundError(
                f"Test dataset not found: {dataset_path}"
            )

        self.test_dataset_path = dataset_path

        print(
            "Test dataset successfully located:",
            self.test_dataset_path
        )

    # --------------------------------------------------------
    # STEP 4: Configure environment
    # --------------------------------------------------------

    def configure_environment(self):

     print("\n[4/6] CONFIGURING ENVIRONMENT", flush=True)

     model_handle = self.config.evaluation_config["model_handle"]
     model_version = str(
        self.config.evaluation_config["model_version"]
    )

     os.environ["PYTHONPATH"] = str(
        self.config.project_dir
    )

     os.environ["TEST_DATASET_PATH"] = str(
        self.test_dataset_path
    )

     os.environ["KAGGLE_MODEL_HANDLE"] = model_handle

     # Variable réellement utilisée dans ton .env
     os.environ["KAGGLE_MODEL_VERSION"] = model_version

     os.environ["EVALUATION_OUTPUT_DIR"] = str(
    self.config.export_dir
                  )

     print(
     "EVALUATION_OUTPUT_DIR:",
     os.environ["EVALUATION_OUTPUT_DIR"],
     flush=True
 )

     os.environ["MLFLOW_TRACKING_URI"] = (
        self.config.mlflow_tracking_uri
    )

     self.config.export_dir.mkdir(
        parents=True,
        exist_ok=True
    )

     os.chdir(self.config.project_dir)

     print("\nEvaluation environment:")
     print("Model handle:", model_handle)
     print("Model version:", model_version)
     print("Test dataset:", self.test_dataset_path)
     print("Export directory:", self.config.export_dir)

     print("Environment configured successfully.")

    # --------------------------------------------------------
    # STEP 5: Run evaluation
    # --------------------------------------------------------

    print("\n===== KAGGLE INPUT DIRECTORIES =====")



    for root, dirs, files in os.walk("/kaggle/input"):
     print(root)
     if root.count(os.sep) > 5:
        dirs[:] = []

    print("===== END INPUT DIRECTORIES =====")
   
   
    def evaluate_model(self):

        print("\n[5/6] STARTING MODEL EVALUATION")

        self.run_command(
            [
                sys.executable,
                "-m",
                self.config.evaluation_module
            ],
            cwd=self.config.project_dir
        )

        print("Model evaluation completed.")

    # --------------------------------------------------------
    # STEP 6: Verify evaluation outputs
    # --------------------------------------------------------

    def verify_outputs(self):

        print("\n[6/6] VERIFYING EVALUATION OUTPUTS")

        required_files = [
            "metrics.json",
            "predictions.csv",
            "evaluation_summary.json"
        ]

        for filename in required_files:

            file_path = (
                self.config.export_dir / filename
            )

            if not file_path.is_file():
                raise FileNotFoundError(
                    f"Evaluation output not found: {file_path}"
                )

            print("Verified:", file_path)

        print("All evaluation outputs verified successfully.")


    def cleanup_working_directory(self):

     print("\n[CLEANUP] Removing unnecessary Kaggle outputs")

     working_dir = Path("/kaggle/working")
     export_dir = self.config.export_dir.resolve()

     for item in working_dir.iterdir():

        # Preserve evaluation results
        if item.resolve() == export_dir:
            continue

        print("Removing:", item)

        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()

     print("Cleanup completed.")
     print("Preserved:", export_dir)

    # --------------------------------------------------------
    # MAIN PIPELINE
    # --------------------------------------------------------

    def run(self):

        print("=" * 65)
        print("KAGGLE MODEL EVALUATION PIPELINE")
        print("=" * 65)

        self.clone_project()

        self.install_dependencies()

        self.load_test_dataset()

        self.configure_environment()

        print("\n===== KAGGLE INPUT DIRECTORIES =====")


        for root, dirs, files in os.walk("/kaggle/input"):
         print(root)
         if root.count(os.sep) > 5:
           dirs[:] = []

         print("===== END INPUT DIRECTORIES =====")

        self.evaluate_model()

        self.verify_outputs()
        # 7. Cleanup unnecessary files
        self.cleanup_working_directory()

        print("\n" + "=" * 65)
        print("KAGGLE EVALUATION PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 65)

        return {
            "model_handle": self.config.evaluation_config["model_handle"],
            "model_version": str(
                self.config.evaluation_config["model_version"]
            ),
            "test_dataset": str(self.test_dataset_path),
            "export_dir": str(self.config.export_dir),
            "status": "completed"
        }


# ============================================================
# 3. APPLICATION ENTRY POINT
# ============================================================

# Configuration injected automatically by KaggleRunner
EVALUATION_CONFIG = None

# __EVALUATION_CONFIG_PLACEHOLDER__


if __name__ == "__main__":

    config = KaggleEvaluationConfig(
        evaluation_config=EVALUATION_CONFIG
    )

    config.validate()

    pipeline = KaggleEvaluationPipeline(
        config=config
    )

    result = pipeline.run()

    print("\nEvaluation result:")
    print(result)


'''
/kaggle/input/models/walidjbeli/phi3-product-extractor/pytorch
'''