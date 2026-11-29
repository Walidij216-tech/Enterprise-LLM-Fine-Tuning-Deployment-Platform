
from pathlib import Path


class ModelSaver:
    """
    Export a fine-tuned model into GGUF format.

    Supported format:
    - GGUF Q4_K_M
    """

    def __init__(self, gguf_dir="gguf_model"):
        self.gguf_dir = Path(gguf_dir)

    def save_model(self, model, tokenizer):
        """
        Export the fine-tuned model into GGUF.

        Returns:
            Dictionary containing the GGUF and Modelfile paths.
        """

        if model is None or tokenizer is None:
            raise ValueError(
                "Model and tokenizer must not be None."
            )

        self.gguf_dir.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        print("\n" + "=" * 60)
        print("EXPORTING FINE-TUNED MODEL TO GGUF")
        print("=" * 60)

        model.save_pretrained_gguf(
            str(self.gguf_dir),
            tokenizer,
            quantization_method="q4_k_m"
        )

        # Unsloth generates the quantized model
        # in a sibling directory ending with _gguf.
        gguf_output_dir = self.gguf_dir.with_name(
            self.gguf_dir.name + "_gguf"
        )

        gguf_files = list(
            gguf_output_dir.rglob("*.gguf")
        )

        quantized_files = [
            file for file in gguf_files
            if "Q4_K_M" in file.name.upper()
        ]

        if not quantized_files:
            raise FileNotFoundError(
                f"No Q4_K_M GGUF file found in "
                f"{gguf_output_dir.resolve()}."
            )

        gguf_file = quantized_files[0]

        modelfile = gguf_output_dir / "Modelfile"

        print("\nGGUF export completed successfully!")
        print(f"GGUF model: {gguf_file.resolve()}")

        if modelfile.exists():
            print(f"Modelfile: {modelfile.resolve()}")

        return {
            "gguf_model": str(gguf_file.resolve()),
            "gguf_directory": str(gguf_output_dir.resolve()),
            "modelfile": (
                str(modelfile.resolve())
                if modelfile.exists()
                else None
            )
        }
