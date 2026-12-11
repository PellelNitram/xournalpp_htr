"""Smoke test of the release zip (ADR 009), used by `make smoke-test-binary`.

The binary runs on a document and its rendering from the HF Hub, and has to
write a PDF with a text layer. On Linux it runs in a container without Python
and Xournal++; Windows has no such container, so it runs on the machine itself.
"""

import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pymupdf
from huggingface_hub import hf_hub_download
from release_assets import asset_name

REPOSITORY = Path(__file__).resolve().parent.parent
ZIP = REPOSITORY / "dist" / asset_name()
CLEAN_IMAGE = "ubuntu:20.04"

DATASET = "PellelNitram/xournalpp_htr_examples"
DATASET_REVISION = "ed50b32ae1588e5ea0ff55db26a1003795a0b1ba"
DOCUMENT = "data/2024-07-26_minimal.xopp"
RENDERING = "data/2024-07-26_minimal.pdf"  # of DOCUMENT, by Xournal++


def fetch(filename: str, target: Path) -> None:
    source = hf_hub_download(
        repo_id=DATASET,
        filename=filename,
        repo_type="dataset",
        revision=DATASET_REVISION,
    )
    shutil.copy(source, target)


def run_in_container(work: Path) -> None:
    subprocess.run(
        ["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}"]
        + ["--env", "HOME=/work", "--volume", f"{work}:/work", CLEAN_IMAGE]
        + ["/work/release/xournalpp_htr/xournalpp_htr", "run"]
        + ["-if", "/work/input.xopp", "--input-pdf", "/work/input.pdf"]
        + ["-of", "/work/output.pdf"],
        check=True,
    )


def run_here(work: Path) -> None:
    subprocess.run(
        [work / "release" / "xournalpp_htr" / "xournalpp_htr.exe", "run"]
        + ["-if", work / "input.xopp", "--input-pdf", work / "input.pdf"]
        + ["-of", work / "output.pdf"],
        check=True,
    )


def main() -> None:
    if not ZIP.is_file():
        raise SystemExit(f"{ZIP} not found; run `make build-binary` first.")

    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        if os.name == "nt":
            with zipfile.ZipFile(ZIP) as archive:
                archive.extractall(work / "release")
        else:
            # `unzip`, because `zipfile` drops executable bits and symlinks.
            subprocess.run(["unzip", "-q", ZIP, "-d", work / "release"], check=True)
        fetch(DOCUMENT, work / "input.xopp")
        fetch(RENDERING, work / "input.pdf")

        (run_here if os.name == "nt" else run_in_container)(work)

        with pymupdf.open(work / "output.pdf") as pdf:
            words = sum(len(page.get_text("words")) for page in pdf)

    if not words:
        raise SystemExit("Smoke test failed: the output PDF has no text layer.")
    print(f"Smoke test passed: {words} words in the text layer.")


if __name__ == "__main__":
    main()
