

# src/train/model_saver.py

import json
import os
import shutil
from pathlib import Path

import kagglehub


class ModelSaver:
    """
    Save and publish PEFT/LoRA adapters to Kaggle Models.
    The base model is not included.
    """

    def __init__(
        self,
        adapter_dir="/kaggle/working/phi3_product_extractor_adapter",
        model_handle=None,
    ):
        self.adapter_dir = Path(adapter_dir)
        self.model_handle = (
            model_handle
            or os.getenv("KAGGLE_MODEL_HANDLE")
        )

    def save_model(
        self,
        model,
        tokenizer,
        metadata=None,
        version_notes="Phi-3 LoRA fine-tuning",
    ):
        if model is None or tokenizer is None:
            raise ValueError("Model and tokenizer are required.")

        # Ensure this is a PEFT model with LoRA adapters.
        if not getattr(model, "peft_config", None):
            raise TypeError(
                "The supplied model does not appear to contain "
                "PEFT adapters. Check LoRAConfig.apply()."
            )

        # Avoid keeping files from an older adapter.
        if self.adapter_dir.exists():
            shutil.rmtree(self.adapter_dir)

        self.adapter_dir.mkdir(parents=True, exist_ok=True)

        print("\nSaving LoRA adapter...")

        # Save adapter weights and adapter configuration only.
        model.save_pretrained(
            str(self.adapter_dir),
            safe_serialization=True,
        )

        # Save tokenizer separately.
        tokenizer.save_pretrained(str(self.adapter_dir))

        # Save metadata needed to reconstruct the model.
        adapter_metadata = {
            "base_model": os.getenv(
                "MODEL_NAME",
                "unsloth/Phi-3-mini-4k-instruct-bnb-4bit",
            ),
            "model_type": "PEFT",
            "fine_tuning_method": "LoRA",
            "adapter_only": True,
        }

        if metadata:
            adapter_metadata.update(metadata)

        metadata_path = self.adapter_dir / "metadata.json"

        metadata_path.write_text(
            json.dumps(
                adapter_metadata,
                indent=4,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )

        # Verify essential adapter files.
        required_files = [
            "adapter_config.json",
            "adapter_model.safetensors",
        ]

        missing = [
            name
            for name in required_files
            if not (self.adapter_dir / name).is_file()
        ]

        if missing:
            raise FileNotFoundError(
                f"Missing adapter files: {missing}"
            )

        print("LoRA adapter saved successfully.")
        print("Directory:", self.adapter_dir)

        # Publish a new Kaggle Model variation version.
        if not self.model_handle:
            raise ValueError(
                "KAGGLE_MODEL_HANDLE is not configured."
            )

        print("\nPublishing adapter to Kaggle Models...")
        print("Handle:", self.model_handle)

        kagglehub.model_upload(
            self.model_handle,
            str(self.adapter_dir),
            version_notes=version_notes,
        )

        print("Kaggle Model upload completed.")

        return {
            "adapter_dir": str(self.adapter_dir),
            "model_handle": self.model_handle,
            "metadata_path": str(metadata_path),
        }
