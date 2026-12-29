
import json
import torch

from pathlib import Path

from peft import PeftModel
from transformers import AutoTokenizer

from unsloth import FastLanguageModel

from src.config.evaluation_config import EvaluationConfig


class ModelEvaluator:
    """
    Evaluate a LoRA adapter using the original Phi-3
    base model and Unsloth.

    The adapter can be loaded from:
    - Kaggle Models (specific version)
    - A local directory (Colab or local machine)
    """

    def __init__(
        self,
        model_handle=None,
        model_version=None,
        max_new_tokens=None,
        adapter_path=None
    ):

        # ----------------------------------------------------
        # 1. Configuration
        # ----------------------------------------------------

        self.model_handle = (
            model_handle
            or EvaluationConfig.KAGGLE_MODEL_HANDLE
        )

        configured_version = (
            model_version
            or EvaluationConfig.KAGGLE_MODEL_VERSION
        )

        self.model_version = (
            str(configured_version)
            if configured_version is not None
            else None
        )

        self.temperature = EvaluationConfig.TEMPERATURE

        self.max_new_tokens = (
            max_new_tokens
            if max_new_tokens is not None
            else EvaluationConfig.MAX_NEW_TOKENS
        )

        self.max_seq_length = EvaluationConfig.MAX_SEQ_LENGTH

        # Base model used during fine-tuning
        self.base_model_name = EvaluationConfig.BASE_MODEL_NAME
        # Optional local adapter directory
        local_adapter = (
           adapter_path
           if adapter_path is not None
           else EvaluationConfig.ADAPTER_PATH
             )

        self.adapter_path = (
           Path(local_adapter).expanduser()
          if local_adapter
          else None
)
       
        # Kaggle information is mandatory only when
        # the adapter is not provided locally.
        if self.adapter_path is None:

            if not self.model_handle:
                raise ValueError(
                    "KAGGLE_MODEL_HANDLE is missing."
                )

            if not self.model_version:
                raise ValueError(
                    "KAGGLE_MODEL_VERSION is missing."
                )

        self.adapter_source = (
           "local"
           if self.adapter_path is not None
           else "kaggle"
                              )

        self.model = None
        self.tokenizer = None

        # ----------------------------------------------------
        # 2. Load adapter and base model
        # ----------------------------------------------------

        self.load_model()

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    def load_model(self):

        print("\n" + "=" * 60)
        print("LOADING LORA MODEL")
        print("=" * 60)

        # ----------------------------------------------------
        # STEP 1: Load adapter
        # ----------------------------------------------------

        if self.adapter_path is not None:

            print("\n[1/4] Loading local LoRA adapter...")

            self.adapter_path = self.adapter_path.resolve()

            if not self.adapter_path.is_dir():
                raise FileNotFoundError(
                    f"Adapter directory not found: "
                    f"{self.adapter_path}"
                )

            print("Adapter source: LOCAL")
            print("Adapter path:", self.adapter_path)

        else:

            print("\n[1/4] Downloading LoRA adapter from Kaggle...")

            print("Model handle:", self.model_handle)
            print("Model version:", self.model_version)

            # Import KaggleHub only when needed
            import kagglehub

            versioned_handle = (
                f"{self.model_handle}/{self.model_version}"
            )

            self.adapter_path = Path(
                kagglehub.model_download(versioned_handle)
            )

            print("Adapter source: KAGGLE")
            print("Adapter downloaded:", self.adapter_path)

        # ----------------------------------------------------
        # Verify adapter files
        # ----------------------------------------------------

        adapter_config = (
            self.adapter_path / "adapter_config.json"
        )

        if not adapter_config.is_file():
            raise FileNotFoundError(
                f"adapter_config.json not found: {adapter_config}"
            )

        adapter_weights = list(
            self.adapter_path.glob("adapter_model.*")
        )

        if not adapter_weights:
            raise FileNotFoundError(
                "LoRA adapter weights were not found."
            )

        # ----------------------------------------------------
        # STEP 2: Read adapter metadata
        # ----------------------------------------------------

        print("\n[2/4] Reading adapter metadata...")

        metadata_path = (
            self.adapter_path / "metadata.json"
        )

        if metadata_path.is_file():

            with open(
                metadata_path,
                "r",
                encoding="utf-8"
            ) as file:

                metadata = json.load(file)

            self.base_model_name = metadata.get(
                "base_model",
                self.base_model_name
            )

        print("Base model:", self.base_model_name)

        # ----------------------------------------------------
        # STEP 3: Load base model and tokenizer
        # ----------------------------------------------------

        print("\n[3/4] Loading Phi-3 base model...")

        self.model, self.tokenizer = (
            FastLanguageModel.from_pretrained(
                model_name=self.base_model_name,
                max_seq_length=self.max_seq_length,
                dtype=None,
                load_in_4bit=EvaluationConfig.LOAD_IN_4BIT
            )
        )

        print("Base model loaded successfully.")

        # ----------------------------------------------------
        # STEP 4: Apply LoRA adapter
        # ----------------------------------------------------

        print("\n[4/4] Applying LoRA adapter...")

        self.model = PeftModel.from_pretrained(
            self.model,
            str(self.adapter_path),
            is_trainable=False
        )

        # Load tokenizer saved with the adapter
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.adapter_path)
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = (
                self.tokenizer.eos_token
            )

        # Activate optimized inference mode
        FastLanguageModel.for_inference(self.model)

        self.model.eval()

        print("\nLoRA model loaded successfully.")

        if self.model_version:
            print("Model version:", self.model_version)

        print("Adapter path:", self.adapter_path)
        print("=" * 60)

    # --------------------------------------------------------
    # BUILD PROMPT
    # --------------------------------------------------------

    @staticmethod
    def build_prompt(html_input):

        return (
            f"### Input: {html_input}\n"
            "### Output:"
        )

    # --------------------------------------------------------
    # PARSE RESPONSE
    # --------------------------------------------------------

    @staticmethod
    def parse_response(response_text):

        if not response_text:
            return {}, False

        try:

            parsed = json.loads(response_text.strip())

            if isinstance(parsed, dict):
                return parsed, True

        except (json.JSONDecodeError, TypeError):
            pass

        try:

            start = response_text.find("{")
            end = response_text.rfind("}")

            if start != -1 and end > start:

                parsed = json.loads(
                    response_text[start:end + 1]
                )

                if isinstance(parsed, dict):
                    return parsed, True

        except (json.JSONDecodeError, TypeError):
            pass

        return {}, False

    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    def predict(self, html_input):

        prompt = self.build_prompt(html_input)

        try:

            inputs = self.tokenizer(
                prompt,
                return_tensors="pt"
            )

            input_device = (
                self.model.get_input_embeddings()
                .weight.device
            )

            inputs = {
                key: value.to(input_device)
                for key, value in inputs.items()
            }

            temperature = float(self.temperature)

            generation_args = {
                "max_new_tokens": self.max_new_tokens,
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "use_cache": True
            }

            if temperature > 0:

                generation_args.update({
                    "do_sample": True,
                    "temperature": temperature
                })

            else:

                generation_args["do_sample"] = False

            with torch.inference_mode():

                generated = self.model.generate(
                    **inputs,
                    **generation_args
                )

            # Remove prompt tokens
            prompt_length = inputs["input_ids"].shape[1]

            generated_tokens = generated[
                0,
                prompt_length:
            ]

            raw_output = self.tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True
            ).strip()

            parsed_output, json_valid = (
                self.parse_response(raw_output)
            )

            return {
                "output": parsed_output,
                "raw_output": raw_output,
                "json_valid": json_valid,
                "error": None
            }

        except Exception as error:

            return {
                "output": {},
                "raw_output": "",
                "json_valid": False,
                "error": str(error)
            }

    # --------------------------------------------------------
    # EVALUATE DATASET
    # --------------------------------------------------------

    def evaluate_dataset(self, test_dataset):

        predictions = []

        for index, example in enumerate(test_dataset):

            print(
                f"Evaluating example "
                f"{index + 1}/{len(test_dataset)}"
            )

            prediction = self.predict(
                example["input"]
            )

            prediction["example_id"] = index + 1

            predictions.append(prediction)

        return predictions







'''
prediction = {
    "output": {
        "name": "Samsung Galaxy S24",
        "price": "$799",
        "category": "Smartphone",
        "manufacturer": "Samsung"
    },
    "raw_output": "{\"name\": \"Samsung Galaxy S24\"}",
    "json_valid": True,
    "error": None
             } 
'''