
import os
import re
import sys
import json
import time
import shutil
import subprocess

from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv

from src.experiments.mlflow_tracker import MLflowTracker


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


class KaggleRunner:
    """
    Orchestrate training and evaluation on separate Kaggle kernels.

    TRAIN:
        Push training kernel.py
        Wait for completion
        The kernel executes train.py
        train.py logs its MLflow run and publishes the LoRA adapter

    EVALUATION:
        Write model version configuration
        Push evaluation kernel.py
        Wait for completion
        The kernel executes evaluation/main.py
        Download evaluation artifacts
        Import metrics and artifacts into local MLflow

    No GGUF download.
    No Ollama installation.
    """

    def __init__(self):

        # ----------------------------------------------------
        # Kaggle kernels
        # ----------------------------------------------------

        self.train_kernel_id = os.getenv(
            "KAGGLE_TRAIN_KERNEL_ID"
        )

        self.train_kernel_dir = self._path(
            os.getenv("KAGGLE_TRAIN_KERNEL_DIR")
        )

        self.eval_kernel_id = os.getenv(
            "KAGGLE_EVAL_KERNEL_ID"
        )

        self.eval_kernel_dir = self._path(
            os.getenv("KAGGLE_EVAL_KERNEL_DIR")
        )

        # ----------------------------------------------------
        # Published model
        # ----------------------------------------------------

        self.model_handle = os.getenv(
            "KAGGLE_MODEL_HANDLE"
        )

        # ----------------------------------------------------
        # Local results
        # ----------------------------------------------------

        self.results_dir = self._path(
            os.getenv(
                "KAGGLE_RESULTS_DIR",
                "artifacts/kaggle_results"
            )
        )

        self.timeout = int(
            os.getenv("KAGGLE_TIMEOUT_SECONDS", "21600")
        )

        self.poll_interval = int(
            os.getenv("KAGGLE_POLL_INTERVAL_SECONDS", "60")
        )

        self.kaggle_executable = shutil.which("kaggle")

        # ----------------------------------------------------
        # Local MLflow configuration
        # ----------------------------------------------------

        self.local_mlflow_uri = os.getenv(
            "LOCAL_MLFLOW_TRACKING_URI"
        )

        self.mlflow_experiment = os.getenv(
            "MLFLOW_EXPERIMENT_NAME",
            "phi3-product-extractor"
        )

    # ========================================================
    # PATH
    # ========================================================

    @staticmethod
    def _path(value):

        if not value:
            return None

        path = Path(value).expanduser()

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        return path.resolve()

    # ========================================================
    # KAGGLE ENVIRONMENT
    # ========================================================

    @staticmethod
    def get_kaggle_env():

        env = os.environ.copy()

        # Preserve Kaggle OAuth authentication.
        env.pop("KAGGLE_USERNAME", None)
        env.pop("KAGGLE_KEY", None)

        return env

    # ========================================================
    # VALIDATION
    # ========================================================

    def validate_configuration(self, action):

        if action == "train":

            kernel_id = self.train_kernel_id
            kernel_dir = self.train_kernel_dir

        elif action == "evaluate":

            kernel_id = self.eval_kernel_id
            kernel_dir = self.eval_kernel_dir

            if not self.model_handle:
                raise ValueError(
                    "KAGGLE_MODEL_HANDLE is missing from .env."
                )

        else:
            raise ValueError(f"Unknown action: {action}")

        if not kernel_id:
            raise ValueError(
                f"KAGGLE_{action.upper()}_KERNEL_ID is missing."
            )

        if kernel_dir is None:
            raise ValueError(
                f"KAGGLE_{action.upper()}_KERNEL_DIR is missing."
            )

        if not kernel_dir.is_dir():
            raise FileNotFoundError(
                f"Kernel directory not found: {kernel_dir}"
            )

        if self.timeout <= 0 or self.poll_interval <= 0:
            raise ValueError(
                "Timeout and poll interval must be positive."
            )

        self.results_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        return kernel_id, kernel_dir

    # ========================================================
    # KAGGLE CLI
    # ========================================================

    def check_kaggle_cli(self):

        if not self.kaggle_executable:
            raise RuntimeError(
                "Kaggle CLI not found in the active environment."
            )

        print("Kaggle executable:", self.kaggle_executable)
        print("Python executable:", sys.executable)

        result = subprocess.run(
            [
                self.kaggle_executable,
                "kernels",
                "list"
            ],
            cwd=PROJECT_ROOT,
            env=self.get_kaggle_env(),
            capture_output=True,
            text=True,
            timeout=60
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Kaggle authentication failed:\n"
                + result.stderr
            )

        print("Kaggle authentication successful.")

    # ========================================================
    # METADATA
    # ========================================================

    def check_metadata(self, kernel_id, kernel_dir):

        metadata_file = (
            kernel_dir / "kernel-metadata.json"
        )

        if not metadata_file.is_file():
            raise FileNotFoundError(
                f"Missing metadata: {metadata_file}"
            )

        with open(
            metadata_file,
            "r",
            encoding="utf-8"
        ) as file:
            metadata = json.load(file)

        if metadata.get("id") != kernel_id:
            raise ValueError(
                f"Kernel ID mismatch.\n"
                f"Expected: {kernel_id}\n"
                f"Found: {metadata.get('id')}"
            )

        code_file_name = metadata.get("code_file")

        if not code_file_name:
            raise ValueError(
                "code_file is missing from kernel-metadata.json."
            )

        code_file = kernel_dir / code_file_name

        if not code_file.is_file():
            raise FileNotFoundError(
                f"Kernel code not found: {code_file}"
            )

        print("Kernel metadata verified:", kernel_id)

    # ========================================================
    # PREPARE EVALUATION CONFIGURATION
    # ========================================================

    def prepare_evaluation_config(self, model_version):

     if not str(model_version).strip():
        raise ValueError("Model version cannot be empty.")

     config = {
        "model_handle": self.model_handle,
        "model_version": str(model_version)
    }

     # 1. Save configuration locally for traceability
     config_file = self.eval_kernel_dir / "evaluation_config.json"

     with open(config_file, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

     # 2. Read Kaggle kernel metadata
     metadata_file = self.eval_kernel_dir / "kernel-metadata.json"

     with open(metadata_file, "r", encoding="utf-8") as file:
        metadata = json.load(file)

     original_code_file = metadata["code_file"]

     # 3. Read original kernel.py
     kernel_file = self.eval_kernel_dir / original_code_file

     with open(kernel_file, "r", encoding="utf-8") as file:
        kernel_code = file.read()

     marker = "# __EVALUATION_CONFIG_PLACEHOLDER__"

     if kernel_code.count(marker) != 1:
        raise ValueError(
            "Expected exactly one evaluation configuration placeholder."
        )

     # 4. Inject configuration directly into Python code
     injected_config = (
        "EVALUATION_CONFIG = "
        + json.dumps(config, indent=4)
    )

     generated_code = kernel_code.replace(
        marker,
        injected_config
    )

     # 5. Generate temporary Python script
     generated_file = self.eval_kernel_dir / "kernel_generated.py"

     with open(generated_file, "w", encoding="utf-8") as file:
        file.write(generated_code)

     # 6. Save original metadata state for restoration
     self._original_code_file = original_code_file
     self._metadata_file = metadata_file
     self._generated_file = generated_file

     metadata["code_file"] = generated_file.name

     with open(metadata_file, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

     print("Evaluation configuration injected:")
     print(json.dumps(config, indent=4))

     return generated_file




    def restore_evaluation_metadata(self):

     if not hasattr(self, "_metadata_file"):
        return

     try:
        with open(self._metadata_file, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        metadata["code_file"] = self._original_code_file

        with open(self._metadata_file, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4)

        print("Original Kaggle metadata restored.")

     finally:
        if self._generated_file.exists():
            self._generated_file.unlink()

        del self._original_code_file
        del self._metadata_file
        del self._generated_file

    # ========================================================
    # PUSH KERNEL
    # ========================================================

    def push_kernel(self, kernel_id, kernel_dir):

        print(f"\nSubmitting Kaggle kernel: {kernel_id}")

        subprocess.run(
            [
                self.kaggle_executable,
                "kernels",
                "push",
                "-p",
                str(kernel_dir)
            ],
            cwd=PROJECT_ROOT,
            env=self.get_kaggle_env(),
            check=True,
            timeout=1200
        )

        print("Kernel submitted successfully.")

    # ========================================================
    # GET KERNEL STATUS
    # ========================================================

    def get_status(self, kernel_id):

        result = subprocess.run(
            [
                self.kaggle_executable,
                "kernels",
                "status",
                kernel_id
            ],
            cwd=PROJECT_ROOT,
            env=self.get_kaggle_env(),
            capture_output=True,
            text=True,
            timeout=60
        )

        output = (
            result.stdout + "\n" + result.stderr
        ).strip()

        if result.returncode != 0:
            raise RuntimeError(
                f"Unable to retrieve status for {kernel_id}:\n"
                f"{output}"
            )

        print(f"[{kernel_id}] {output}")

        return output.upper()

    # ========================================================
    # WAIT FOR COMPLETION
    # ========================================================

    def wait_for_completion(self, kernel_id):

        print(f"\nWaiting for Kaggle kernel: {kernel_id}")

        start_time = time.monotonic()

        while True:

            elapsed = time.monotonic() - start_time

            if elapsed >= self.timeout:
                raise TimeoutError(
                    f"Kaggle kernel timed out: {kernel_id}"
                )

            status = self.get_status(kernel_id)

            # Avoid matching INCOMPLETE as COMPLETE.
            if re.search(r"(?<![A-Z])COMPLETE(?![A-Z])", status):
                print("Kaggle execution completed.")
                return

            if re.search(
                r"(?<![A-Z])(ERROR|FAILED|CANCELLED|CANCELED)(?![A-Z])",
                status
            ):
                raise RuntimeError(
                    f"Kaggle execution failed:\n{status}"
                )

            time.sleep(self.poll_interval)

    # ========================================================
    # DOWNLOAD KAGGLE OUTPUTS
    # ========================================================

    def download_outputs(self, kernel_id, execution_name):

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        output_dir = (
            self.results_dir
            / f"{execution_name}_{timestamp}"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        print("\nDownloading Kaggle kernel outputs...")

        subprocess.run(
            [
                self.kaggle_executable,
                "kernels",
                "output",
                kernel_id,
                "-p",
                str(output_dir)
            ],
            cwd=PROJECT_ROOT,
            env=self.get_kaggle_env(),
            check=True,
            timeout=1800
        )

        print("Outputs downloaded to:", output_dir)

        return output_dir

    # ========================================================
    # FIND EXPORTED FILE
    # ========================================================

    @staticmethod
    def find_output_file(output_dir, filename):

        matches = list(
            Path(output_dir).rglob(filename)
        )

        if not matches:
            raise FileNotFoundError(
                f"{filename} not found in Kaggle outputs."
            )

        if len(matches) > 1:
            print(
                f"Warning: multiple {filename} files found. "
                f"Using: {matches[0]}"
            )

        return matches[0]

    # ========================================================
    # FLATTEN NUMERIC METRICS
    # ========================================================

    @staticmethod
    def flatten_metrics(data, prefix=""):

        result = {}

        if not isinstance(data, dict):
            return result

        for key, value in data.items():

            name = (
                f"{prefix}.{key}"
                if prefix
                else str(key)
            )

            if isinstance(value, dict):
                result.update(
                    KaggleRunner.flatten_metrics(
                        value,
                        name
                    )
                )

            elif isinstance(value, (int, float)) and not isinstance(
                value, bool
            ):
                result[name[:250]] = float(value)

        return result

    # ========================================================
    # IMPORT EVALUATION INTO LOCAL MLFLOW
    # ========================================================

    def import_evaluation_to_local_mlflow(
        self,
        output_dir,
        model_version
    ):

        summary_file = self.find_output_file(
            output_dir,
            "evaluation_summary.json"
        )

        metrics_file = self.find_output_file(
            output_dir,
            "metrics.json"
        )

        predictions_file = self.find_output_file(
            output_dir,
            "predictions.csv"
        )

        with open(
            summary_file,
            "r",
            encoding="utf-8"
        ) as file:
            summary = json.load(file)

        metrics = self.flatten_metrics(
            summary.get("metrics", {})
        )

        if not metrics:
            raise ValueError(
                "No numeric evaluation metrics found."
            )

        # Create local MLflow tracker.
        local_tracker = MLflowTracker(
            tracking_uri=self.local_mlflow_uri,
            experiment_name=self.mlflow_experiment
        )

        run_name = f"Phi3-Evaluation-V{model_version}"

        with local_tracker.start_run(run_name):

            local_tracker.set_tags({
                "stage": "evaluation",
                "platform": "Kaggle",
                "model_format": "PEFT-LoRA",
                "model_version": str(model_version),
                "remote_mlflow_run_id": str(
                    summary.get("mlflow_run_id", "unknown")
                )
            })

            local_tracker.log_params({
                "model_handle": self.model_handle,
                "model_version": str(model_version),
                "evaluation_type": "test",
                "test_examples": summary.get(
                    "test_examples",
                    0
                )
            })

            # Log numeric metrics locally.
            for key, value in metrics.items():
                local_tracker.log_metrics({
                    key: value
                }, prefix="test.")

            # Import the original evaluation report.
            local_tracker.log_artifact(
                str(summary_file)
            )

            local_tracker.log_artifact(
                str(metrics_file)
            )

            local_tracker.log_artifact(
                str(predictions_file)
            )

        print("\nEvaluation imported into local MLflow.")
        print("Local experiment:", self.mlflow_experiment)
        print("Model version:", model_version)
        print("Metrics:", metrics)

        return {
            "summary": str(summary_file),
            "metrics": str(metrics_file),
            "predictions": str(predictions_file),
            "local_mlflow_experiment": self.mlflow_experiment,
            "model_version": str(model_version),
            "metrics_values": metrics
        }

    # ========================================================
    # TRAINING
    # ========================================================

    def run_training(self):

        print("\n" + "=" * 65)
        print("KAGGLE TRAINING EXECUTION")
        print("=" * 65)

        kernel_id, kernel_dir = (
            self.validate_configuration("train")
        )

        self.check_kaggle_cli()

        self.check_metadata(
            kernel_id,
            kernel_dir
        )

        self.push_kernel(
            kernel_id,
            kernel_dir
        )

        self.wait_for_completion(kernel_id)

        print("\nTRAINING COMPLETED SUCCESSFULLY.")
        print("The training kernel is responsible for:")
        print("- Running train.py")
        print("- Logging training and validation to MLflow")
        print("- Publishing the LoRA adapter to Kaggle Models")

        return {
            "status": "completed",
            "kernel_id": kernel_id,
            "model_handle": self.model_handle
        }

    # ========================================================
    # EVALUATION
    # ========================================================

    def run_evaluation(self, model_version):

        print("\n" + "=" * 65)
        print(f"KAGGLE EVALUATION - MODEL VERSION {model_version}")
        print("=" * 65)

        kernel_id, kernel_dir = self.validate_configuration("evaluate")

        self.check_kaggle_cli()

        self.prepare_evaluation_config(model_version)

        try:
         self.check_metadata(kernel_id, kernel_dir)

         self.push_kernel(kernel_id, kernel_dir)

        finally:
         self.restore_evaluation_metadata()

        self.wait_for_completion(kernel_id)

        output_dir = self.download_outputs(
         kernel_id,
         f"evaluation_v{model_version}"
         )

        local_result = self.import_evaluation_to_local_mlflow(
        output_dir=output_dir,
        model_version=model_version
            )

        print("\n" + "=" * 65)
        print("EVALUATION PIPELINE COMPLETED")
        print("=" * 65)

        return {
            "status": "completed",
            "kernel_id": kernel_id,
            "output_dir": str(output_dir),
            **local_result
        }


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Kaggle training and evaluation orchestrator"
    )

    parser.add_argument(
        "action",
        choices=["train", "evaluate"]
    )

    parser.add_argument(
        "--model-version",
        type=str
    )

    args = parser.parse_args()

    runner = KaggleRunner()

    if args.action == "train":

        result = runner.run_training()

    else:

        if not args.model_version:
            parser.error(
                "--model-version is required for evaluation."
            )

        result = runner.run_evaluation(
            args.model_version
        )

    print("\nFinal result:")
    print(json.dumps(result, indent=4, default=str))
