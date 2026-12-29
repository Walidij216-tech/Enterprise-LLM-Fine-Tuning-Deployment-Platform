
import os
import mlflow

from pathlib import Path
from dotenv import load_dotenv

from src.config.evaluation_config import EvaluationConfig
from src.evaluation.metrics import MetricsCalculator
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.benchmark import Benchmark
from src.data.loader import DatasetLoader
from src.experiments.mlflow_tracker import MLflowTracker


def main():

    # --------------------------------------------------------
    # 1. Load environment variables
    # --------------------------------------------------------

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    load_dotenv(
        PROJECT_ROOT / ".env",
        override=False
    )

    dataset_path = EvaluationConfig.TEST_DATASET_PATH

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Test dataset not found: {dataset_path}"
        )

    print("=" * 60)
    print("STARTING MODEL EVALUATION")
    print("=" * 60)

    print("Test dataset:", dataset_path)

    # --------------------------------------------------------
    # 2. Initialize components
    # --------------------------------------------------------

    loader = DatasetLoader(dataset_path)

    metrics_calculator = MetricsCalculator()

    evaluator = ModelEvaluator(
        model_handle=EvaluationConfig.KAGGLE_MODEL_HANDLE,
        model_version=EvaluationConfig.KAGGLE_MODEL_VERSION,
        adapter_path=EvaluationConfig.ADAPTER_PATH
    )

    benchmark = Benchmark(
        output_dir=EvaluationConfig.OUTPUT_DIR
    )

    tracking_uri = (
    os.getenv("COLAB_MLFLOW_TRACKING_URI")
    or os.getenv("LOCAL_MLFLOW_TRACKING_URI")
)

    mlflow_tracker = MLflowTracker(
    tracking_uri=tracking_uri
)

    run_name = os.getenv(
        "MLFLOW_EVALUATION_RUN_NAME",
        "model-evaluation"
    )

    # Identify adapter source
    adapter_source = evaluator.adapter_source

    # --------------------------------------------------------
    # 3. Start MLflow evaluation run
    # --------------------------------------------------------

    with mlflow_tracker.start_run(run_name):

        mlflow_tracker.set_tags({
            "stage": "evaluation",
            "model_name": evaluator.base_model_name,
            "evaluation_type": "test",
            "adapter_source": adapter_source,
            "model_version": (
                evaluator.model_version or "unknown"
            )
        })

        # ----------------------------------------------------
        # 4. Load test dataset
        # ----------------------------------------------------

        test_dataset = loader.load_dataset()

        print(
            f"Number of test examples: {len(test_dataset)}"
        )

        # ----------------------------------------------------
        # 5. Log evaluation configuration
        # ----------------------------------------------------

        mlflow_tracker.log_params({
            "test_dataset": str(dataset_path),
            "test_examples": len(test_dataset),
            "evaluation_type": "test",
            "base_model": evaluator.base_model_name,
            "adapter_source": adapter_source,
            "model_version": (
                evaluator.model_version or "unknown"
            ),
            "temperature": evaluator.temperature,
            "max_new_tokens": evaluator.max_new_tokens
        })

        # ----------------------------------------------------
        # 6. Generate predictions
        # ----------------------------------------------------

        print("\nGenerating predictions...")

        predictions = evaluator.evaluate_dataset(
            test_dataset
        )

        # ----------------------------------------------------
        # 7. Extract expected outputs
        # ----------------------------------------------------

        references = [
            example["output"]
            for example in test_dataset
        ]

        # ----------------------------------------------------
        # 8. Calculate metrics
        # ----------------------------------------------------

        metrics = metrics_calculator.calculate_metrics(
            predictions,
            references
        )

        benchmark.display_metrics(metrics)

        # ----------------------------------------------------
        # 9. Log metrics to MLflow
        # ----------------------------------------------------

        mlflow_tracker.log_metrics(
            metrics,
            prefix="test."
        )

        # ----------------------------------------------------
        # 10. Export evaluation results
        # ----------------------------------------------------

        benchmark.export_evaluation_results(
          metrics=metrics,
          predictions=predictions,
          test_dataset=test_dataset,
          model_version=evaluator.model_version or "unknown",
          adapter_source=adapter_source,
          base_model_name=evaluator.base_model_name
)

        # Save an additional metrics report in MLflow
        mlflow_tracker.log_dict(
            metrics,
            "test_metrics.json"
        )

    print("\nEvaluation completed successfully!")
    print("Results directory:", EvaluationConfig.OUTPUT_DIR)


if __name__ == "__main__":
    main()
