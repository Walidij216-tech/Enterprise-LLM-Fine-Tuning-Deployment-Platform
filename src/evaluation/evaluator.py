
import json
import torch

from src.config.evaluation_config import EvaluationConfig


class ModelEvaluator:
    """
    Evaluate a fine-tuned model directly with Transformers/Unsloth.
    
    """

    def __init__(
        self,
        model_handle=None,
        model_version=None,
        max_new_tokens=None
    ):

        self.model_name = EvaluationConfig.MODEL_NAME

        self.model_handle = (
            model_handle
            or EvaluationConfig.KAGGLE_MODEL_HANDLE
        )

        self.model_version = str(
            model_version
            or EvaluationConfig.KAGGLE_MODEL_VERSION
        )

        self.temperature = EvaluationConfig.TEMPERATURE

        self.max_new_tokens = (
            max_new_tokens
            or EvaluationConfig.MAX_NEW_TOKENS
        )

        if not self.model_handle:
            raise ValueError("KAGGLE_MODEL_HANDLE is missing.")

        # Activate optimized inference mode
        from unsloth import FastLanguageModel
        FastLanguageModel.for_inference(self.model)

    @staticmethod
    def build_prompt(html_input):
        """
        Keep the same prompt prefix used during training.
        """
        return (
            f"### Input: {html_input}\n"
            "### Output:"
        )

    @staticmethod
    def parse_response(response_text):
        """
        Extract a JSON object from the generated response.
        """
        if not response_text:
            return {}, False

        try:
            parsed = json.loads(response_text.strip())

            if isinstance(parsed, dict):
                return parsed, True

        except (json.JSONDecodeError, TypeError):
            pass

        # Fallback: find the first JSON object in the response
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

    def predict(self, html_input):
        """
        Generate one prediction locally in the Kaggle GPU runtime.
        """
        prompt = self.build_prompt(html_input)

        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt"
            )

            input_device = (
                self.model.get_input_embeddings().weight.device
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

            # Remove prompt tokens from generated sequence
            prompt_length = inputs["input_ids"].shape[1]

            generated_tokens = generated[
                0,
                prompt_length:
            ]

            raw_output = self.tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True
            ).strip()

            parsed_output, json_valid = self.parse_response(
                raw_output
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

    def evaluate_dataset(self, test_dataset):
        """
        Generate predictions for all test examples.
        """
        predictions = []

        for index, example in enumerate(test_dataset):

            print(
                f"Evaluating example "
                f"{index + 1}/{len(test_dataset)}"
            )

            prediction = self.predict(example["input"])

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