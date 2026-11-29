
import os
import shutil
import subprocess
import tempfile
import zipfile

from pathlib import Path


class ModelDownloader:
    """
    Download Kaggle outputs, extract the GGUF model,
    generate the Ollama Modelfile and install the model.
    """

    def __init__(
        self,
        kernel_id,
        destination_dir="models/gguf_model",
        ollama_model_name="product-extractor:latest"
    ):
        self.kernel_id = kernel_id
        self.destination_dir = Path(destination_dir).resolve()
        self.ollama_model_name = ollama_model_name

        self.destination_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # -----------------------------------------------------
    # 1. DOWNLOAD KAGGLE OUTPUTS
    # -----------------------------------------------------

    def download_outputs(self, output_dir, env=None):

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        command = [
            "kaggle",
            "kernels",
            "output",
            self.kernel_id,
            "-p",
            str(output_dir),
            "-o"
        ]

        print("\nDownloading Kaggle outputs...")

        subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=env,
            check=True
        )

        return output_dir

    # -----------------------------------------------------
    # 2. EXTRACT ZIP ARCHIVE
    # -----------------------------------------------------

    def extract_archive(self, archive_path, extract_dir):

        extract_dir = Path(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(archive_path, "r") as archive:

            root = extract_dir.resolve()

            for member in archive.infolist():

                target = (
                    extract_dir / member.filename
                ).resolve()

                if not target.is_relative_to(root):
                    raise ValueError(
                        "Unsafe path in ZIP archive."
                    )

            archive.extractall(extract_dir)

        return extract_dir

    # -----------------------------------------------------
    # 3. GENERATE OLLAMA MODELFILE
    # -----------------------------------------------------

    def create_modelfile(self, gguf_file):

        gguf_file = Path(gguf_file)

        modelfile_content = f'''
# =========================================================
# 1. BASE MODEL
# =========================================================

FROM ./{gguf_file.name}


# =========================================================
# 2. GENERATION PARAMETERS
# =========================================================

PARAMETER temperature 0.7
PARAMETER top_p 0.9


# =========================================================
# 3. STOP SEQUENCES
# =========================================================

PARAMETER stop "<|end_of_text|>"
PARAMETER stop "<|user|>"


# =========================================================
# 4. PROMPT TEMPLATE
# =========================================================

TEMPLATE """<|user|>
{{{{ .Prompt }}}}<|assistant|>
"""


# =========================================================
# 5. SYSTEM INSTRUCTION
# =========================================================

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
    # 4. INSTALL MODEL INTO OLLAMA
    # -----------------------------------------------------

    def install_ollama(self, modelfile_path):

        if not shutil.which("ollama"):
            raise FileNotFoundError(
                "Ollama CLI not found. Install Ollama first."
            )

        print("\nCreating Ollama model...")

        command = [
            "ollama",
            "create",
            self.ollama_model_name,
            "-f",
            str(Path(modelfile_path).resolve())
        ]

        subprocess.run(
            command,
            cwd=str(self.destination_dir),
            check=True
        )

        print("\nChecking Ollama installation...")

        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            check=True
        )

        if self.ollama_model_name.split(":")[0] not in result.stdout:
            raise RuntimeError(
                "Model creation could not be verified with ollama list."
            )

        print("\nOllama model installed successfully!")
        print("Model name:", self.ollama_model_name)

    # -----------------------------------------------------
    # 5. COPY GGUF + GENERATE MODELFILE + INSTALL
    # -----------------------------------------------------

    def install_model(self, extracted_dir):

        extracted_dir = Path(extracted_dir)

        gguf_files = list(
            extracted_dir.rglob("*.gguf")
        )

        if not gguf_files:
            raise FileNotFoundError(
                "No GGUF file found in downloaded outputs."
            )

        quantized_files = [
            file for file in gguf_files
            if "Q4_K_M" in file.name.upper()
        ]

        if not quantized_files:
            raise FileNotFoundError(
                "Q4_K_M model not found."
            )

        gguf_file = quantized_files[0]

        # Copy GGUF into the local project.
        local_gguf = (
            self.destination_dir / gguf_file.name
        )

        shutil.copy2(
            gguf_file,
            local_gguf
        )

        print("\nGGUF copied:")
        print(local_gguf)

        # Generate Modelfile automatically.
        modelfile_path = self.create_modelfile(
            local_gguf
        )

        # Create and register model in Ollama.
        self.install_ollama(
            modelfile_path
        )

        return {
            "gguf_model": str(local_gguf),
            "modelfile": str(modelfile_path),
            "ollama_model": self.ollama_model_name
        }

    # -----------------------------------------------------
    # 6. COMPLETE DOWNLOAD AND INSTALLATION WORKFLOW
    # -----------------------------------------------------

    def download_and_install(self, env=None):

        with tempfile.TemporaryDirectory(
            prefix="kaggle_model_"
        ) as temporary_dir:

            temporary_dir = Path(temporary_dir)

            download_dir = temporary_dir / "outputs"
            extract_dir = temporary_dir / "extracted"

            # Download Kaggle outputs.
            self.download_outputs(
                download_dir,
                env=env
            )

            # Find ZIP archive.
            archives = list(
                download_dir.rglob("*.zip")
            )

            if not archives:
                raise FileNotFoundError(
                    "No ZIP archive found in Kaggle outputs."
                )

            archive_path = archives[0]

            # Extract ZIP.
            self.extract_archive(
                archive_path,
                extract_dir
            )

            # Copy GGUF, generate Modelfile and install Ollama.
            return self.install_model(
                extract_dir
            )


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
    print(result)

