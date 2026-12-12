import argparse
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_PIPELINE = "2026-11-23_online_word_detector_hub_simple_htr_ondb_beam_vocab"

# `plugin/main.lua` shows the same address.
ISSUES_URL = "https://github.com/PellelNitram/xournalpp_htr/issues"
REPORT_HINT = (
    f"If this looks like a bug, please report it at {ISSUES_URL} "
    "with the output of `xournalpp_htr doctor`."
)


def export_to_pdf_with_xournalpp(input_file: Path, output_file: Path) -> None:
    """Export a Xournal(++) file to PDF using Xournal++.

    This function uses the `xournalpp` command-line tool to convert a Xournal(++) file
    specified by `input_file` to a PDF file specified by `output_file`. If the export fails
    for any reason, an exception is raised.

    :param input_file: Path to the input Xournal(++) file.
    :type input_file: Path
    :param output_file: Path to the output PDF file.
    :type output_file: Path
    :raises RuntimeError: If the PDF export fails.

    .. note::
       Ensure that Xournal++ is installed and available in the system's PATH.

    .. code-block:: python

        from pathlib import Path
        from xournalpp_htr.utils import export_to_pdf_with_xournalpp

        input_path = Path('/path/to/input/file.xopp')
        output_path = Path('/path/to/output/file.pdf')

        try:
            export_to_pdf_with_xournalpp(input_path, output_path)
            print("Export successful!")
        except RuntimeError as e:
            print(f"Export failed: {e}")
    """

    if not input_file.exists():
        raise ValueError(f'input file "{input_file}" does not exist.')

    command = f'xournalpp "{input_file}" -p "{output_file}"'
    export_result = subprocess.run(
        command, shell=True, capture_output=True, env=child_env()
    )

    return_code_fail = export_result.returncode != 0
    stdout_fail = "PDF file successfully created" not in export_result.stderr.decode(
        "utf-8"
    )
    file_existing_fail = not output_file.exists()

    if return_code_fail or stdout_fail or file_existing_fail:
        raise RuntimeError(
            f"PDF export failed: {return_code_fail=}, {stdout_fail=}, {file_existing_fail=}"
        )

    return output_file


def child_env() -> dict[str, str]:
    """Environment for starting system programs.

    A PyInstaller binary puts its bundled libraries on ``LD_LIBRARY_PATH``;
    system programs must not load those, so the original value is restored.
    """
    env = dict(os.environ)
    if getattr(sys, "frozen", False):
        original = env.pop("LD_LIBRARY_PATH_ORIG", None)
        if original is None:
            env.pop("LD_LIBRARY_PATH", None)
        else:
            env["LD_LIBRARY_PATH"] = original
    return env


def parse_arguments(cli_string: None | str = None):
    """Parse the arguments of ``xournalpp_htr run``."""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    add_run_arguments(parser)
    args = vars(parser.parse_args(cli_string.split() if cli_string else None))
    return args


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options of ``xournalpp_htr run`` to ``parser``."""
    parser.add_argument(
        "-if",
        "--input-file",
        type=lambda p: Path(p).absolute(),
        required=True,
        help="Path to the input Xournal or Xournal++ file.",
    )
    parser.add_argument(
        "-of",
        "--output-file",
        type=lambda p: Path(p).absolute(),
        required=True,
        help="Path to the output PDF file.",
    )
    parser.add_argument(
        "--input-pdf",
        type=lambda p: Path(p).absolute(),
        required=False,
        help="PDF rendering of the input file, e.g. made by the plugin. "
        "The text layer is added to it. "
        "Without it, the `xournalpp` command renders the input file.",
    )
    # v-- TODO: Make optional
    parser.add_argument(
        "-p",
        "--pipeline",
        type=str,
        required=False,
        default=DEFAULT_PIPELINE,
        help="The pipeline to use for handwriting recognition.",
    )  # TODO: Introduce dummy pipeline called "test_lua_to_python"; TODO: Register pipelines somehow to allow choice keyword here; also add "none"; default to latest pipeline
    parser.add_argument(
        "--log-file",
        type=lambda p: Path(p).absolute(),
        required=False,
        help="Also write the output of this run, and any error, to this file, "
        "replacing its content. The plugin sets it, as Xournal++ has no console.",
    )
    parser.add_argument(
        "-pid",
        "--prediction-image-dir",
        type=lambda p: Path(p).absolute(),
        required=False,
        help="If provided, images of the pages with overlaid "
        "predictions are stored in the provided folder. "
        "Useful for debugging purposes.",
    )
    parser.add_argument(
        "-sp",
        "--show-predictions",
        action="store_true",
        help="Store the predictions and bounding boxes "
        "visibly in the output file if enabled. "
        "Useful for debugging purposes. "
        "Otherwise only store invisible text.",
    )
    parser.add_argument(
        "--small-text",
        action="store_true",
        help="Use a fixed small font size (6pt) for prediction text instead of "
        "scaling text to fill the bounding box. "
        "Useful with --show-predictions to reduce visual clutter.",
    )


def get_env_variable(name: str, default=None):
    """
    Retrieve the value of an environment variable.

    Args:
        name (str): The name of the environment variable to retrieve.
        default (optional): The default value to return if the environment
            variable is not set. Defaults to None.

    Returns:
        The value of the environment variable if it is set, or the default
        value if provided.

    Raises:
        ValueError: If the environment variable is not set and no default
        value is provided.
    """
    value = os.getenv(name, default)
    if value is None:
        raise ValueError(f"Environment variable '{name}' is not set.")
    return value
