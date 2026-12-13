
import os
os.environ["UNSLOTH_USE_FCEL"] = "0"

import json
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables BEFORE project imports
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Project imports
from src.data.loader import DatasetLoader
from src.train.model_loader import ModelManager
from src.train.lora import LoRAConfig
from src.train.trainer import TrainerManager
from src.train.model_saver import ModelSaver
from src.experiments.mlflow_tracker import MLflowTracker

TRAINING_DATASET_PATH = os.getenv("TRAINING_DATASET_PATH")
VALIDATION_DATASET_PATH = os.getenv("VALIDATION_DATASET_PATH")


def main():

    print("\n" + "=" * 60)
    print("LLM FINE-TUNING PIPELINE")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. Initialize managers
    # ---------------------------------------------------------

    print("\n[1/8] Initializing managers...", flush=True)

    try:
     # Check dataset paths
     print("\nChecking dataset paths...", flush=True)

     if not TRAINING_DATASET_PATH:
        raise ValueError("TRAINING_DATASET_PATH is not defined.")

     if not VALIDATION_DATASET_PATH:
        raise ValueError("VALIDATION_DATASET_PATH is not defined.")

     if not Path(TRAINING_DATASET_PATH).is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAINING_DATASET_PATH}"
        )

     if not Path(VALIDATION_DATASET_PATH).is_file():
        raise FileNotFoundError(
            f"Validation dataset not found: {VALIDATION_DATASET_PATH}"
        )

     # Initialize ModelManager
     print("Initializing ModelManager...", flush=True)
     model_manager = ModelManager()
     print("ModelManager initialized.", flush=True)

     # Initialize TrainerManager
     print("Initializing TrainerManager...", flush=True)
     trainer_manager = TrainerManager()
     print("TrainerManager initialized.", flush=True)

     # Initialize datasets
     print("Initializing DatasetLoaders...", flush=True)
     train_dataset_loader = DatasetLoader(TRAINING_DATASET_PATH)
     val_dataset_loader = DatasetLoader(VALIDATION_DATASET_PATH)
     print("DatasetLoaders initialized.", flush=True)

     # Initialize LoRA
     print("Initializing LoRAConfig...", flush=True)
     lora_config = LoRAConfig()
     print("LoRAConfig initialized.", flush=True)

     # Initialize ModelSaver
     print("Initializing ModelSaver...", flush=True)
     adapter_dir = os.getenv(
                             "LORA_ADAPTER_DIR",
                              "/kaggle/working/phi3_product_extractor_adapter"
                            )

     model_saver = ModelSaver(
                        adapter_dir=adapter_dir,
                        model_handle=os.getenv("KAGGLE_MODEL_HANDLE"),
                             )
     
     print("ModelSaver initialized.", flush=True)

     # Initialize MLflow
     print("Initializing MLflowTracker...", flush=True)
     mlflow_tracker = MLflowTracker()
     print("MLflowTracker initialized.", flush=True)

     run_name = os.getenv(
        "MLFLOW_TRAINING_RUN_NAME",
        "Phi3_LoRA_Training"
    )

    except Exception:  
      import traceback

      print("\nMANAGER INITIALIZATION FAILED:", flush=True)
      traceback.print_exc()
      raise
    
    run_name = os.getenv(
            "MLFLOW_TRAINING_RUN_NAME",
            "Phi3_LoRA_Training"
        )

    # ---------------------------------------------------------
    # START ONE MLFLOW RUN FOR THE ENTIRE PIPELINE
    # ---------------------------------------------------------

    with mlflow_tracker.start_run(run_name):

        print("\nMLflow run started successfully.")

        # ---------------------------------------------------------
        # 2. Check GPU and display model information
        # ---------------------------------------------------------

        print("\n[2/8] Checking GPU and model configuration...")

        model_manager.check_gpu()

        model_info = model_manager.get_model_info()

        print("Model configuration:")
        print(model_info)

        # Log model information
        mlflow_tracker.set_tags({
        "stage": "training",
        "base_model": "Phi-3 Mini 4K",
        "fine_tuning": "LoRA",
        "model_format": "PEFT",
        "storage": "Kaggle Models",
                           })
        
        if isinstance(model_info, dict):
            mlflow_tracker.log_params(model_info)

        # ---------------------------------------------------------
        # 3. Load datasets
        # ---------------------------------------------------------

        print("\n[3/8] Loading datasets...")

        train_data = train_dataset_loader.load_dataset()
        validation_data = val_dataset_loader.load_dataset()

        print(f"Training examples:   {len(train_data)}")
        print(f"Validation examples: {len(validation_data)}")

        # Log dataset information
        mlflow_tracker.log_params({
            "train_examples": len(train_data),
            "validation_examples": len(validation_data),
            "base_model": "unsloth/Phi-3-mini-4k-instruct-bnb-4bit",
            "fine_tuning": "LoRA"
        })

        # ---------------------------------------------------------
        # 4. Format datasets
        # ---------------------------------------------------------

        print("\n[4/8] Formatting datasets...")

        train_dataset = model_manager.prepare_dataset(train_data)

        validation_dataset = model_manager.prepare_dataset(
            validation_data
        )

        print("Datasets formatted successfully.")

        # ---------------------------------------------------------
        # 5. Load base model
        # ---------------------------------------------------------

        print("\n[5/8] Loading base model...")

        model, tokenizer = model_manager.load_model()

        print("Base model loaded successfully.")

        # ---------------------------------------------------------
        # 6. Apply LoRA adapters
        # ---------------------------------------------------------

        print("\n[6/8] Applying LoRA adapters...")

        lora_config.display_config()
        lora_config.validate_config()

        model = lora_config.apply(model)

        print("LoRA adapters applied successfully.")

        # ---------------------------------------------------------
        # 7. Create trainer and start fine-tuning
        # ---------------------------------------------------------

        print("\n[7/8] Creating trainer...")

        trainer_manager.create_training_arguments()

        trainer = trainer_manager.create_trainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset
        )

        # Display training configuration
        training_info = trainer_manager.get_training_info()

        print("\nTraining configuration:")
        print(json.dumps(training_info, indent=4, default=str))

        # Log training parameters
        mlflow_tracker.log_params(training_info)

        print("\n" + "=" * 60)
        print("STARTING FINE-TUNING")
        print("=" * 60)

        training_results = trainer_manager.train()

        print("\n" + "=" * 60)
        print("TRAINING COMPLETED")
        print("=" * 60)

        print(training_results)

        # Log training metrics
        train_metrics = getattr(
            training_results,
            "metrics",
            training_results if isinstance(training_results, dict) else {}
        )

        mlflow_tracker.log_metrics(
            train_metrics,
            prefix="train."
        )

        # ---------------------------------------------------------
        # 8. Evaluate and save fine-tuned model
        # ---------------------------------------------------------

        print("\n[8/8] Evaluating and saving the model...")

        # Validation evaluation
        validation_results = trainer_manager.evaluate()

        print("\nValidation results:")
        print(validation_results)

        # Log validation metrics
        mlflow_tracker.log_metrics(
            validation_results,
            prefix="validation."
        )

        # Save validation results as an MLflow artifact
        if isinstance(validation_results, dict):
            mlflow_tracker.log_dict(
                validation_results,
                "validation_results.json"
            )

        # Save training configuration as an MLflow artifact
        mlflow_tracker.log_dict(
            training_info,
            "training_configuration.json"
        )

        # Save the fine-tuned model in GGUF format
        saved_paths = model_saver.save_model(
           model=trainer.model,
           tokenizer=tokenizer,
           metadata={
            "training_configuration": training_info,
            "validation_metrics": validation_results,
            "lora_configuration": {
            "rank": lora_config.r,
            "alpha": lora_config.alpha,
            "dropout": lora_config.dropout,
            "target_modules": lora_config.target_modules,
           },
          },

          version_notes=os.getenv(
          "KAGGLE_MODEL_VERSION_NOTES",
          "Phi-3 Mini - LoRA fine-tuning"
         ),
                )

        print("\nPublished adapter information:")
        print(json.dumps(saved_paths, indent=4))

        mlflow_tracker.set_tags({
       "model_format": "PEFT",
       "adapter_storage": "Kaggle Models",
       "adapter_only": "true",
         })

        mlflow_tracker.log_params({
         "adapter_format": "PEFT",
         "base_model": "unsloth/Phi-3-mini-4k-instruct-bnb-4bit",
            })

        print("\n" + "=" * 60)
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 60)

    # ---------------------------------------------------------
    # MLflow run is automatically closed here
    # ---------------------------------------------------------

    print("\nMLflow run completed and closed successfully.")


if __name__ == "__main__":
    main()

