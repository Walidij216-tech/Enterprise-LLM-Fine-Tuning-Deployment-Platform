
import shutil
import subprocess
import tempfile
import zipfile

from pathlib import Path


class ModelDownloader:
    """
    Download Kaggle kernel outputs and install
    the GGUF model into the local project.
    """

    def __init__(
        self,
        kernel_id,
        destination_dir="models/gguf_model"
    ):

        self.kernel_id = kernel_id

        self.destination_dir = Path(
            destination_dir
        )

        self.destination_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def download_outputs(self, output_dir,env=None):

        output_dir = Path(output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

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

    def extract_archive(self, archive_path, extract_dir):

        extract_dir = Path(extract_dir)
        extract_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        with zipfile.ZipFile(
            archive_path,
            "r"
        ) as archive:

            # Prevent extraction outside the target directory.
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

        # Copy the model to local project.
        local_gguf = (
            self.destination_dir / gguf_file.name
        )

        shutil.copy2(
            gguf_file,
            local_gguf
        )

        # Copy Ollama Modelfile if present.
        modelfiles = list(
            extracted_dir.rglob("Modelfile")
        )

        local_modelfile = None

        if modelfiles:

            local_modelfile = (
                self.destination_dir / "Modelfile"
            )

            shutil.copy2(
                modelfiles[0],
                local_modelfile
            )

        print("\nModel installed successfully!")

        print("GGUF:", local_gguf.resolve())

        if local_modelfile:
            print(
                "Modelfile:",
                local_modelfile.resolve()
            )

        return {
            "gguf_model": str(
                local_gguf.resolve()
            ),
            "modelfile": (
                str(local_modelfile.resolve())
                if local_modelfile
                else None
            )
        }

    def download_and_install(self,env=None):

        with tempfile.TemporaryDirectory(
            prefix="kaggle_model_"
        ) as temporary_dir:

            temporary_dir = Path(temporary_dir)

            download_dir = (
                temporary_dir / "outputs"
            )

            extract_dir = (
                temporary_dir / "extracted"
            )

            self.download_outputs(
                download_dir,
                env=env
            )

            archives = list(
                download_dir.rglob("*.zip")
            )

            if not archives:
                raise FileNotFoundError(
                    "No ZIP archive found in Kaggle outputs."
                )

            archive_path = archives[0]

            self.extract_archive(
                archive_path,
                extract_dir
            )

            return self.install_model(
                extract_dir
            )
