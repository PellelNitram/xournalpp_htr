from pathlib import Path

import pytest

from xournalpp_htr.run_htr import parse_arguments
from xournalpp_htr.shortcuts import export_xournalpp_to_pdf_with_htr


@pytest.mark.installation
def test_parse_arguments_empty() -> None:
    """Test `parse_arguments` with no command-line arguments.

    Ensures that `parse_arguments` raises a `SystemExit` exception when
    called without arguments. This typically occurs when required
    arguments are missing, triggering `sys.exit()`.

    Marked with `installation` for selective test runs.

    :returns: None
    """
    with pytest.raises(SystemExit):
        parse_arguments()


@pytest.mark.installation
def test_parse_arguments_full() -> None:
    """
    Test the `parse_arguments` function with a full set of input arguments.

    This test verifies that the `parse_arguments` function correctly
    parses a complete set of command-line arguments.
    """
    args = parse_arguments("-if input -of output -p dummy -pid dir -sp")
    assert len(args) == 6
    assert args["input_file"].stem == "input"
    assert args["output_file"].stem == "output"
    assert args["pipeline"] == "dummy"
    assert args["prediction_image_dir"].stem == "dir"
    assert args["show_predictions"]


def test_main(get_path_to_minimal_test_data: Path, tmp_path: Path) -> None:
    """Tests the `main` function using minimal test data.

    Note: This function is currently not executed in Github Actions due to
    the requirement of a specific `Xournal++` version for the
    `export_to_pdf_with_xournalpp` function.

    :param get_path_to_minimal_test_data: Fixture to obtain path to the
                                          minimal test data file.
    :param tmp_path: Temporary path fixture used for storing the output
                     PDF file as a temporary file.
    """

    args = {
        "input_file": get_path_to_minimal_test_data,
        "output_file": tmp_path / Path("test_main.pdf"),
        "pipeline": "2026-11-23_online_word_detector_hub_simple_htr_ondb_beam_vocab",  # TODO: Add a `dummy` to test pipeline w/o ML part
        "prediction_image_dir": None,
        "show_predictions": False,
        "small_text": False,
    }

    export_xournalpp_to_pdf_with_htr(args)


@pytest.mark.slow
def test_main_htr_pipeline_native(
    get_path_to_minimal_test_data: Path, tmp_path: Path
) -> None:
    args = {
        "input_file": get_path_to_minimal_test_data,
        "output_file": tmp_path / Path("test_main_htr_pipeline_native.pdf"),
        "pipeline": "2026-06-07_htr_pipeline_native",
        "prediction_image_dir": None,
        "show_predictions": False,
        "small_text": False,
    }

    export_xournalpp_to_pdf_with_htr(args)


@pytest.mark.slow
def test_main_yolo_detector_trocr(
    get_path_to_minimal_test_data: Path, tmp_path: Path
) -> None:
    pytest.importorskip("transformers", reason="needs the `trocr` extra")
    args = {
        "input_file": get_path_to_minimal_test_data,
        "output_file": tmp_path / Path("test_main_yolo_detector_trocr.pdf"),
        "pipeline": "2026-10-05_yolo_detector_trocr",
        "prediction_image_dir": None,
        "show_predictions": False,
        "small_text": False,
    }

    export_xournalpp_to_pdf_with_htr(args)


@pytest.mark.slow
@pytest.mark.parametrize(
    "pipeline",
    ["2026-10-09_yolo_detector_ppocrv5", "2026-10-09_ppocrv5_det_rec"],
)
def test_main_ppocrv5(
    pipeline: str, get_path_to_minimal_test_data: Path, tmp_path: Path
) -> None:
    pytest.importorskip("rapidocr", reason="needs the `ppocr` extra")
    args = {
        "input_file": get_path_to_minimal_test_data,
        "output_file": tmp_path / Path(f"test_main_{pipeline}.pdf"),
        "pipeline": pipeline,
        "prediction_image_dir": None,
        "show_predictions": False,
        "small_text": False,
    }

    export_xournalpp_to_pdf_with_htr(args)


@pytest.mark.slow
def test_main_indra_page(get_path_to_minimal_test_data: Path, tmp_path: Path) -> None:
    pytest.importorskip("indra_ocr", reason="needs the `indra` extra")
    pipeline = "2026-11-21_indra_page"
    args = {
        "input_file": get_path_to_minimal_test_data,
        "output_file": tmp_path / Path(f"test_main_{pipeline}.pdf"),
        "pipeline": pipeline,
        "prediction_image_dir": None,
        "show_predictions": False,
        "small_text": False,
    }

    export_xournalpp_to_pdf_with_htr(args)


@pytest.mark.slow
@pytest.mark.parametrize(
    "pipeline",
    [
        "2026-11-09_yolo_detector_lfm3_vl",
        "2026-11-21_rnote_lfm3_vl",
    ],
)
def test_main_lfm3_vl(
    pipeline: str, get_path_to_minimal_test_data: Path, tmp_path: Path
) -> None:
    from xournalpp_htr.inference_models import LFM3VLModel

    try:
        LFM3VLModel.from_pretrained()
    except ConnectionError:
        pytest.skip("needs a running llama-server, see LFM3VLModel")
    args = {
        "input_file": get_path_to_minimal_test_data,
        "output_file": tmp_path / Path(f"test_main_{pipeline}.pdf"),
        "pipeline": pipeline,
        "prediction_image_dir": None,
        "show_predictions": False,
        "small_text": False,
    }

    export_xournalpp_to_pdf_with_htr(args)
