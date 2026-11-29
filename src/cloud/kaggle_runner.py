
import os
import subprocess
import shutil
import time
import json
import sys

from pathlib import Path
from dotenv import load_dotenv

from src.cloud.model_downloader import ModelDownloader


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables from the root .env file
load_dotenv(PROJECT_ROOT / ".env")


class KaggleRunner:
    """
    Control remote fine-tuning on Kaggle.

    Workflow:
    - Push kernel
    - Wait for execution
    - Download outputs
    - Install GGUF model locally
    """

    def __init__(
        self,
        kernel_id=None,
        kernel_dir=None,
        destination_dir=None,
        timeout=None,
        poll_interval=None
    ):

        # Read configuration from .env
        self.kernel_id = (
            kernel_id or os.getenv("KAGGLE_KERNEL_ID")
        )

        if not self.kernel_id:
            raise ValueError(
                "KAGGLE_KERNEL_ID is missing from .env"
            )

        self.kernel_dir = PROJECT_ROOT / (
            kernel_dir or os.getenv("KAGGLE_KERNEL_DIR")
        )

        self.destination_dir = PROJECT_ROOT / (
            destination_dir or os.getenv(
                "MODEL_DOWNLOAD_DIR"
            )
        )

        self.timeout = int(
            timeout if timeout is not None
            else os.getenv("KAGGLE_TIMEOUT_SECONDS")
        )

        self.poll_interval = int(
            poll_interval if poll_interval is not None
            else os.getenv("KAGGLE_POLL_INTERVAL_SECONDS")
        )

        self.downloader = ModelDownloader(
            kernel_id=self.kernel_id,
            destination_dir=self.destination_dir
        )
    def get_kaggle_env(self):
     """
     Preserve Kaggle OAuth authentication.
     Remove legacy credential overrides.
     """
     env = os.environ.copy()

     env.pop("KAGGLE_USERNAME", None)
     env.pop("KAGGLE_KEY", None)

     return env


    def check_kaggle_cli(self):
     """
     Diagnose Kaggle CLI installation and authentication.
     """

     kaggle_path = shutil.which("kaggle")

     if kaggle_path is None:
        raise RuntimeError(
            "Kaggle CLI is not installed. Run: pip install kaggle"
        )

     env = self.get_kaggle_env()

     print("Kaggle CLI detected.")
     print(f"Kaggle executable: {kaggle_path}")
     print(f"Python executable: {sys.executable}")
     print("Checking Kaggle authentication...")

     result = subprocess.run(
        ["kaggle", "kernels", "list"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60
    )

     print(f"Return code: {result.returncode}")
     print(f"STDOUT:\n{result.stdout!r}")
     print(f"STDERR:\n{result.stderr!r}")

     if result.returncode != 0:
        raise RuntimeError(
            "Kaggle authentication or API request failed. "
            "Check the diagnostic output above."
        )

     print("Kaggle authentication successful.")

    def check_metadata(self):

        metadata_file = self.kernel_dir / "kernel-metadata.json"

        if not metadata_file.exists():
            raise FileNotFoundError(
                f"Missing metadata file: {metadata_file}"
            )

        with open(metadata_file, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        if metadata.get("id") != self.kernel_id:
            raise ValueError(
                "Kernel ID does not match metadata."
            )

        code_file = self.kernel_dir / metadata["code_file"]

        if not code_file.exists():
            raise FileNotFoundError(
                f"Kernel code not found: {code_file}"
            )

    def push_kernel(self):

        print("\nUploading and starting Kaggle kernel...")

        subprocess.run(
            [
                "kaggle",
                "kernels",
                "push",
                "-p",
                str(self.kernel_dir)
            ],
            cwd=PROJECT_ROOT,
            env=self.get_kaggle_env(),
            check=True
        )

        print("Kernel submitted successfully.")

    def get_status(self):

        result = subprocess.run(
            [
                "kaggle",
                "kernels",
                "status",
                self.kernel_id
            ],
            cwd=PROJECT_ROOT,
            env=self.get_kaggle_env(),
            capture_output=True,
            text=True
        )

        output = (
            result.stdout + "\n" + result.stderr
        ).strip()

        if result.returncode != 0:
            raise RuntimeError(
                f"Unable to retrieve Kaggle status:\n{output}"
            )

        print("Kaggle status:", output)

        return output.upper()

    def wait_for_completion(self):

        print("\nWaiting for Kaggle training...")

        start_time = time.monotonic()

        while True:

            if time.monotonic() - start_time > self.timeout:
                raise TimeoutError(
                    "Kaggle training exceeded the configured timeout."
                )

            status = self.get_status()

            if "COMPLETE" in status:
                print("\nKaggle training completed.")
                return

            if any(
                keyword in status
                for keyword in ("ERROR", "FAILED", "CANCELLED")
            ):
                raise RuntimeError(
                    f"Kaggle training failed:\n{status}"
                )

            time.sleep(self.poll_interval)

    def download_model(self):

        print("\nDownloading fine-tuned model...")

        return self.downloader.download_and_install(
            env=self.get_kaggle_env()
        )

    def run(self):

        print("=" * 60)
        print("REMOTE KAGGLE FINE-TUNING")
        print("=" * 60)

        self.check_kaggle_cli()
        self.check_metadata()
        self.push_kernel()
        self.wait_for_completion()

        model_paths = self.download_model()

        print("\n" + "=" * 60)
        print("REMOTE TRAINING PIPELINE COMPLETED")
        print("=" * 60)

        print("Local GGUF:", model_paths["gguf_model"])

        return model_paths


if __name__ == "__main__":

    # All configuration is loaded from .env
    runner = KaggleRunner()

    result = runner.run()

    print("\nFinal result:")
    print(result)

