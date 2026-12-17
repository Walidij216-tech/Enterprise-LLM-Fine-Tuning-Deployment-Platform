
import os
from pathlib import Path

from dotenv import load_dotenv
import mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class MLflowTracker:

    def __init__(self,
    tracking_uri=None,
    experiment_name=None):
        # Build an absolute SQLite database path
        if tracking_uri is None:
         database_path = PROJECT_ROOT / "mlflow.db"
         tracking_uri = f"sqlite:///{database_path.as_posix()}"


        # Configure MLflow
        mlflow.set_tracking_uri(tracking_uri)

        self.experiment_name = ( experiment_name or os.getenv(
            "MLFLOW_EXPERIMENT_NAME",
            "phi3-product-extractor"
        ))

        mlflow.set_experiment(self.experiment_name)

    def start_run(self, run_name):
        """Start a new independent MLflow run."""

        # Close any previously active run
        if mlflow.active_run() is not None:
            mlflow.end_run()

        # Always create a new run
        return mlflow.start_run(
            run_name=run_name,
            nested=False
        )

    @staticmethod
    def end_run():
        """End the current MLflow run."""

        if mlflow.active_run() is not None:
            mlflow.end_run()

    @staticmethod
    def _flatten_dict(data, parent_key=""):
        """Convert nested dictionaries into flat MLflow parameters."""

        flattened = {}

        if not isinstance(data, dict):
            return flattened

        for key, value in data.items():
            new_key = f"{parent_key}.{key}" if parent_key else str(key)

            if isinstance(value, dict):
                flattened.update(
                    MLflowTracker._flatten_dict(value, new_key)
                )

            elif value is not None and isinstance(
                value, (str, int, float, bool)
            ):
                flattened[new_key] = str(value)[:500]

        return flattened

    @staticmethod
    def log_params(params):
        """Log experiment parameters."""

        if not isinstance(params, dict):
            return

        flattened = MLflowTracker._flatten_dict(params)

        if flattened:
            mlflow.log_params(flattened)

    @staticmethod
    def log_metrics(metrics, prefix=""):
        """Log numeric metrics only."""

        if not isinstance(metrics, dict):
            return

        numeric_metrics = {}

        for key, value in metrics.items():
            metric_name = f"{prefix}{key}"

            if isinstance(value, dict):
                MLflowTracker.log_metrics(
                    value,
                    f"{metric_name}."
                )

            elif isinstance(value, (int, float)) and not isinstance(
                value, bool
            ):
                numeric_metrics[metric_name] = float(value)

        if numeric_metrics:
            mlflow.log_metrics(numeric_metrics)

    @staticmethod
    def log_dict(data, artifact_file):
        """Save JSON reports as MLflow artifacts."""

        mlflow.log_dict(data, artifact_file)

    @staticmethod
    def log_artifact(file_path):
        """Save a file inside the current MLflow run."""

        path = Path(file_path)

        if path.is_file():
            mlflow.log_artifact(str(path))
        else:
            print(f"Artifact not found: {path}")

    @staticmethod
    def set_tags(tags):
        """Add experiment metadata."""

        if isinstance(tags, dict):
            mlflow.set_tags(tags)
