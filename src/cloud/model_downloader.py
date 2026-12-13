

import os
import re
import shutil
import subprocess
import tempfile
import zipfile

from pathlib import Path


class ModelDownloader:
    """
    Download selected Kaggle outputs, extract the GGUF model,
    generate the Ollama Modelfile and install the model.
    """

    GGUF_FILENAME = "Phi-3-mini-4k-instruct.Q4_K_M.gguf"
    ZIP_FILENAME = "product-extractor.zip"

    def __init__(
        self,
        kernel_id,
        destination_dir="models/gguf_model",
        ollama_model_name="product-extractor"
    ):
        self.kernel_id = kernel_id
        self.destination_dir = Path(destination_dir).resolve()
        self.ollama_model_name = ollama_model_name

        self.destination_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # -----------------------------------------------------
    # 1. LOCATE KAGGLE CLI
    # -----------------------------------------------------

    def get_kaggle_executable(self):

        kaggle_executable = shutil.which("kaggle")

        # Fallback: search in the active Python environment.
        if not kaggle_executable:
            import sys

            scripts_dir = Path(sys.executable).parent

            candidates = [
                scripts_dir / "kaggle.exe",
                scripts_dir / "kaggle"
            ]

            for candidate in candidates:
                if candidate.exists():
                    kaggle_executable = str(candidate)
                    break

        if not kaggle_executable:
            raise FileNotFoundError(
                "Kaggle CLI not found. "
                "Install it in your active Python environment."
            )

        return kaggle_executable

    # -----------------------------------------------------
    # 2. DOWNLOAD ONLY REQUIRED KAGGLE OUTPUTS
    # -----------------------------------------------------

    def download_outputs(self, output_dir, env=None):

        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        kaggle_executable = self.get_kaggle_executable()

        process_env = os.environ.copy()

        if env:
            process_env.update(env)

        # Download only the ZIP archive and the GGUF model.
        file_pattern = (
            r"(?i).*Phi-3-mini-4k-instruct\.Q4_K_M\.gguf$"
              )

        command = [
            kaggle_executable,
            "kernels",
            "output",
            self.kernel_id,
            "-p",
            str(output_dir),
            "--file-pattern",
            file_pattern,
            "--force"
        ]

        print("\nDownloading Kaggle model artifacts...")
        print("Kernel:", self.kernel_id)
        print("Destination:", output_dir)

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=process_env,
            check=False
        )

        if result.stdout:
            print("\nKaggle output:")
            print(result.stdout)

        if result.returncode != 0:
            raise RuntimeError(
                "Kaggle output download failed.\n"
                f"Return code: {result.returncode}\n"
                f"Error: {result.stderr}"
            )

        downloaded_files = [
            file for file in output_dir.rglob("*")
            if file.is_file()
        ]

        print("\nDownloaded files:")

        for file in downloaded_files:
            size_mb = file.stat().st_size / (1024 ** 2)

            print(
                f"- {file.name} "
                f"({size_mb:.2f} MB)"
            )

        if not downloaded_files:
            raise FileNotFoundError(
                "Kaggle command succeeded but no files were downloaded."
            )

        return output_dir

    # -----------------------------------------------------
    # 3. VALIDATE GGUF FILE
    # -----------------------------------------------------

    def validate_gguf(self, gguf_file):

        gguf_file = Path(gguf_file)

        if not gguf_file.exists():
            raise FileNotFoundError(
                f"GGUF file does not exist: {gguf_file}"
            )

        if gguf_file.stat().st_size < 1024 * 1024:
            raise ValueError(
                f"GGUF file is suspiciously small: {gguf_file}\n"
                "The downloaded file may be incomplete "
                "or a Git LFS pointer."
            )

        with gguf_file.open("rb") as file:
            magic = file.read(4)

        if magic != b"GGUF":
            raise ValueError(
                f"Invalid GGUF header: {gguf_file}"
            )

        print("\nGGUF validation successful.")
        print(
            f"Model size: "
            f"{gguf_file.stat().st_size / (1024 ** 3):.2f} GB"
        )

        return gguf_file

    # -----------------------------------------------------
    # 4. FIND THE QUANTIZED GGUF MODEL
    # -----------------------------------------------------

    def find_gguf_model(self, directory):

        directory = Path(directory)

        gguf_files = list(
            directory.rglob("*.gguf")
        )

        if not gguf_files:
            raise FileNotFoundError(
                f"No GGUF file found in: {directory}"
            )

        quantized_files = [
            file for file in gguf_files
            if "Q4_K_M" in file.name.upper()
        ]

        if not quantized_files:
            raise FileNotFoundError(
                "No Q4_K_M quantized model found."
            )

        # Prefer the exact expected model filename.
        exact_matches = [
            file for file in quantized_files
            if file.name == self.GGUF_FILENAME
        ]

        gguf_file = (
            exact_matches[0]
            if exact_matches
            else quantized_files[0]
        )

        return self.validate_gguf(gguf_file)

    # -----------------------------------------------------
    # 5. EXTRACT ZIP ARCHIVE SAFELY
    # -----------------------------------------------------

    def extract_archive(self, archive_path, extract_dir):

        archive_path = Path(archive_path)
        extract_dir = Path(extract_dir).resolve()

        if not zipfile.is_zipfile(archive_path):
            raise ValueError(
                f"Invalid ZIP archive: {archive_path}"
            )

        extract_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        with zipfile.ZipFile(archive_path, "r") as archive:

            for member in archive.infolist():

                target = (
                    extract_dir / member.filename
                ).resolve()

                if not target.is_relative_to(extract_dir):
                    raise ValueError(
                        "Unsafe path detected in ZIP archive."
                    )

            archive.extractall(extract_dir)

        print("\nZIP archive extracted successfully.")
        print("Extraction directory:", extract_dir)

        return extract_dir

    # -----------------------------------------------------
    # 6. GENERATE OLLAMA MODELFILE
    # -----------------------------------------------------

    def create_modelfile(self, gguf_file):

        gguf_file = Path(gguf_file)

        modelfile_content = f'''
# =========================================================
# 1. BASE MODEL
# =========================================================

# Specifies the GGUF file containing the fine-tuned model.
# Ollama loads this file as the base model.
#
# The path is relative to the directory where the Modelfile
# is located (or the build context used by Ollama).

FROM ./gguf_model/Phi-3-mini-4k-instruct.Q4_K_M.gguf


# =========================================================
# 2. GENERATION PARAMETERS
# =========================================================

# Controls the randomness of generated responses.
# Lower values (e.g., 0.2) produce more deterministic outputs.
# Higher values (e.g., 0.9) produce more creative responses.
PARAMETER temperature 0.7


# Controls nucleus sampling.
# The model considers tokens whose cumulative probability
# reaches the specified threshold.
# Lower values restrict token selection.
PARAMETER top_p 0.9


# =========================================================
# 3. STOP SEQUENCES
# =========================================================

# Stops generation when the specified token is generated.
# This token marks the end of the model's response.
PARAMETER stop "<|end_of_text|>"


# Stops generation when a new user message begins.
# Prevents the model from generating beyond its response.
PARAMETER stop "<|user|>"


# =========================================================
# 4. PROMPT TEMPLATE
# =========================================================

# Defines how Ollama structures the input prompt
# before sending it to the model.
#
# .Prompt represents the user's input.

TEMPLATE """<|user|>
{{ .Prompt }}<|assistant|>
"""


# =========================================================
# 5. SYSTEM INSTRUCTION
# =========================================================

# Defines the assistant's general behavior.
# This instruction is applied as the system prompt.

SYSTEM """You are a helpful AI assistant."""

'''.strip()

        modelfile_path = (
            self.destination_dir / "Modelfile"
        )

        modelfile_path.write_text(
            modelfile_content,
            encoding="utf-8"
        )

        print("\nModelfile generated:")
        print(modelfile_path)

        return modelfile_path

    # -----------------------------------------------------
    # 7. INSTALL MODEL INTO OLLAMA
    # -----------------------------------------------------


    def install_ollama(self, modelfile_path):

     if not shutil.which("ollama"):
        raise FileNotFoundError(
            "Ollama CLI not found. Install Ollama first."
        )

     # Normalize model name.
     model_name = self.ollama_model_name.strip()

     if not model_name:
        raise ValueError("Ollama model name cannot be empty.")

     print("\nCreating Ollama model...")
     print("Model name:", model_name)
     print("Modelfile:", modelfile_path)

     command = [
        "ollama",
        "create",
        model_name,
        "-f",
        str(Path(modelfile_path).resolve())
    ]

     result = subprocess.run(
        command,
        cwd=str(self.destination_dir),
        capture_output=True,
        text=True,
        check=False
    )

     if result.stdout:
        print(result.stdout)

     if result.stderr:
        print(result.stderr)

     if result.returncode != 0:
        raise RuntimeError(
            "Ollama model creation failed.\n"
            f"Command: {command}\n"
            f"Error: {result.stderr}"
        )

     # Verify installation.
     print("\nChecking Ollama installation...")

     verification = subprocess.run(
        ["ollama", "list"],
        capture_output=True,
        text=True,
        check=True
    )

     print(verification.stdout)

     if model_name.split(":")[0] not in verification.stdout:
        raise RuntimeError(
            "Model creation could not be verified."
        )

     print("\nOllama model installed successfully!")
     print("Model name:", model_name)


    # -----------------------------------------------------
    # 8. COPY GGUF + GENERATE MODELFILE + INSTALL
    # -----------------------------------------------------

    def install_model(self, gguf_file):

        gguf_file = self.validate_gguf(gguf_file)

        local_gguf = (
            self.destination_dir / gguf_file.name
        )

        # Avoid copying the file onto itself.
        if gguf_file.resolve() != local_gguf.resolve():
            print("\nCopying GGUF model...")

            shutil.copy2(
                gguf_file,
                local_gguf
            )

        print("\nGGUF model ready:")
        print(local_gguf)

        modelfile_path = self.create_modelfile(
            local_gguf
        )

        self.install_ollama(
            modelfile_path
        )

        return {
            "gguf_model": str(local_gguf),
            "modelfile": str(modelfile_path),
            "ollama_model": self.ollama_model_name
        }

    # -----------------------------------------------------
    # 9. COMPLETE DOWNLOAD AND INSTALLATION WORKFLOW
    # -----------------------------------------------------

    def download_and_install(self, env=None):

        with tempfile.TemporaryDirectory(
            prefix="kaggle_model_"
        ) as temporary_dir:

            temporary_dir = Path(temporary_dir)

            download_dir = temporary_dir / "outputs"
            extract_dir = temporary_dir / "extracted"

            # Step 1: Download only the required artifacts.
            self.download_outputs(
                download_dir,
                env=env
            )

            # Step 2: Look for the direct GGUF download.
            direct_gguf = list(
                download_dir.rglob(self.GGUF_FILENAME)
            )

            if direct_gguf:
                print("\nDirect GGUF file found.")

                gguf_file = self.validate_gguf(
                    direct_gguf[0]
                )

            else:
                # Step 3: If needed, use the ZIP archive.
                archives = list(
                    download_dir.rglob(self.ZIP_FILENAME)
                )

                if not archives:
                    raise FileNotFoundError(
                        "Neither the expected GGUF model "
                        "nor product-extractor.zip was downloaded."
                    )

                archive_path = archives[0]

                print("\nUsing ZIP archive:")
                print(archive_path)

                self.extract_archive(
                    archive_path,
                    extract_dir
                )

                gguf_file = self.find_gguf_model(
                    extract_dir
                )

            # Step 4: Copy model, generate Modelfile,
            # and install into Ollama.
            return self.install_model(
                gguf_file
            )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    kernel_id = os.getenv(
        "KAGGLE_KERNEL_ID",
        "walidjbeli/phi3-fine-tuning"
    )

    downloader = ModelDownloader(
        kernel_id=kernel_id,
        destination_dir="models/gguf_model",
        ollama_model_name="product-extractor:latest"
    )

    result = downloader.download_and_install()

    print("\nInstallation result:")

    for key, value in result.items():
        print(f"{key}: {value}")

