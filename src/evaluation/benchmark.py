
import json
import csv
import mlflow

from pathlib import Path
from src.config.evaluation_config import EvaluationConfig


class Benchmark:
    """
    Run and manage the model evaluation benchmark.
    """

    def __init__(self, output_dir=None):

        self.test_dataset_path = EvaluationConfig.TEST_DATASET_PATH

        self.output_dir = Path(
            output_dir
            if output_dir is not None
            else EvaluationConfig.OUTPUT_DIR
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def save_metrics(self, metrics):

        metrics_path = self.output_dir / "metrics.json"

        with open(metrics_path, "w", encoding="utf-8") as file:
            json.dump(
                metrics,
                file,
                indent=4,
                ensure_ascii=False,
                default=str
            )

        print(f"Metrics saved to: {metrics_path}")

        return metrics_path

    def save_predictions(self, predictions, test_dataset):

        if len(predictions) != len(test_dataset):
            raise ValueError(
                "Predictions count does not match test dataset size."
            )

        predictions_path = self.output_dir / "predictions.csv"

        with open(
            predictions_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "example_id",
                    "input",
                    "expected_output",
                    "predicted_output",
                    "json_valid",
                    "error"
                ]
            )

            writer.writeheader()

            for index, (prediction, example) in enumerate(
                zip(predictions, test_dataset)
            ):

                writer.writerow({
                    "example_id": prediction.get("example_id", index),
                    "input": json.dumps(
                        example["input"],
                        ensure_ascii=False
                    ),
                    "expected_output": json.dumps(
                        example["output"],
                        ensure_ascii=False
                    ),
                    "predicted_output": json.dumps(
                        prediction.get("output"),
                        ensure_ascii=False
                    ),
                    "json_valid": prediction.get("json_valid", False),
                    "error": prediction.get("error", "")
                })

        print(f"Predictions saved to: {predictions_path}")

        return predictions_path

    def export_evaluation_results(
        self,
        metrics,
        predictions,
        test_dataset,
        model_version,
        adapter_source="kaggle",
        base_model_name=None
    ):

        # 1. Save evaluation results
        metrics_file = self.save_metrics(metrics)

        predictions_file = self.save_predictions(
            predictions,
            test_dataset
        )

        # 2. Retrieve active MLflow run
        active_run = mlflow.active_run()

        if active_run is None:
            raise RuntimeError(
                "No active MLflow run during evaluation export."
            )

        # 3. Create evaluation summary
        summary = {
         "execution_type": "evaluation",
         "model_version": str(model_version),
         "adapter_source": adapter_source,
         "base_model": base_model_name,
         "mlflow_run_id": active_run.info.run_id,
         "test_examples": len(test_dataset),
         "metrics": metrics,
         "files": {
        "metrics": metrics_file.name,
        "predictions": predictions_file.name
    }
}
        summary_file = self.output_dir / "evaluation_summary.json"

        with open(summary_file, "w", encoding="utf-8") as file:
            json.dump(
                summary,
                file,
                indent=4,
                ensure_ascii=False,
                default=str
            )

        # 4. Log exported files as MLflow artifacts
        mlflow.log_artifact(str(metrics_file))
        mlflow.log_artifact(str(predictions_file))
        mlflow.log_artifact(str(summary_file))

        print(f"Evaluation summary saved to: {summary_file}")

        return {
            "summary": summary_file,
            "metrics": metrics_file,
            "predictions": predictions_file
        }

    @staticmethod
    def display_metrics(metrics):

        print("\n" + "=" * 55)
        print("MODEL EVALUATION RESULTS")
        print("=" * 55)

        print(f"Field Accuracy:        {metrics['field_accuracy']:.2%}")
        print(f"Exact Match Accuracy:  {metrics['exact_match_accuracy']:.2%}")
        print(f"Precision:             {metrics['precision']:.2%}")
        print(f"Recall:                {metrics['recall']:.2%}")
        print(f"F1-score:              {metrics['f1_score']:.2%}")
        print(f"JSON Validity:         {metrics['json_validity']:.2%}")
        print(f"Total Examples:        {metrics['total_examples']}")
        print(f"Correct Examples:      {metrics['correct_examples']}")

        print("=" * 55)
