# Architecture

This page describes the architecture of Xournal++ HTR from the perspective of its three user-facing entry points: the **CLI**, the **Xournal++ plugin**, and the **web demo**.

## Overview

All three entry points feed into the same core HTR pipeline, which converts a Xournal++ document (`.xoj`/`.xopp`) into a searchable PDF:

```mermaid
graph LR
    A["Xournal++ Plugin<br/>(Lua)"] -->|subprocess| CLI
    CLI["CLI<br/>(cli.py)"] --> P["HTR Pipeline<br/>(shortcuts.py)"]
    D["Web Demo<br/>(Gradio)"] --> P
    P --> PDF["Searchable PDF"]
```

## Entry Points

### CLI (`xournalpp_htr/cli.py`)

The single `xournalpp_htr` command with subcommands (see [ADR 009](ADRs/009_distribution_via_prebuilt_binary_and_curl_installer.md#command-line-interface)):

| Subcommand | Does | Code |
|---|---|---|
| `run` | Creates the searchable PDF | `shortcuts.export_xournalpp_to_pdf_with_htr()` |
| `setup` | Installs (`--remove`: removes) the plugin | `installation.py` |
| `download` | Fetches a pipeline's models | `download.py` |
| `doctor` | Checks the installation | `doctor.py` |

```bash
xournalpp_htr run \
    -if input.xopp \
    -of output.pdf \
    [-p PIPELINE_NAME] \
    [-pid PREDICTION_IMAGE_DIR] \
    [-sp]
```

### Xournal++ Plugin (`plugin/main.lua`)

A Lua plugin that integrates into Xournal++ as a menu item (`Tools > Xournal++ HTR`, shortcut `Ctrl+F1`). It prompts the user for a save location and then calls `xournalpp_htr run` via `os.execute`. Its `config.lua`, written by `xournalpp_htr setup`, holds the path of the executable.

### Web Demo (`scripts/demo.py`)

A Gradio app deployed as a HuggingFace Space (via `Dockerfile`). It provides a browser-based UI where users upload `.xoj`/`.xopp` files and step through the pipeline interactively. Unlike the CLI and plugin, the demo calls the pipeline functions directly (not via `shortcuts.py`) and displays the first page as a preview. It optionally logs interactions to Supabase for analytics and data donation.

## Core Pipeline

The pipeline in `shortcuts.py` runs three sequential steps:

```mermaid
graph TD
    INPUT[".xoj / .xopp file"] --> PIPELINE["export_xournalpp_to_pdf_with_htr()"]

    subgraph "Step 1: Export"
        PIPELINE --> S1["export_to_pdf_with_xournalpp()<br/>(skipped with --input-pdf)"]
        S1 -->|"xournalpp CLI"| TMP["Temporary PDF<br/>(no text layer)"]
    end

    subgraph "Step 2: Recognise"
        PIPELINE --> DOC["get_document()"]
        DOC -->|"Document object"| CP["compute_predictions()"]
        CP --> RENDER["save_page_as_image()<br/>(matplotlib, 150 DPI)"]
        RENDER --> HTR["detect + recognise<br/>(per pipeline)"]
        HTR --> PRED["Predictions dict"]
    end

    subgraph "Step 3: Embed"
        PIPELINE --> WRITE["write_predictions_to_PDF()"]
        TMP --> WRITE
        PRED --> WRITE
        WRITE -->|"PyMuPDF"| OUT["Output PDF<br/>(with text layer)"]
    end
```

### Step 1: Export to PDF

The input file is converted into a temporary PDF, which preserves the original visual layout (drawings, backgrounds, etc.). The plugin does this itself with `app.export` and passes the PDF via `--input-pdf`. Without that option, `utils.export_to_pdf_with_xournalpp()` shells out to the `xournalpp` CLI.

### Step 2: HTR Predictions

1. **Parse document** -- `documents.get_document()` decompresses the gzip XML and parses it with BeautifulSoup into a `Document` containing `Page` > `Layer` > `Stroke` objects. A factory function dispatches to `XournalDocument` (`.xoj`) or `XournalppDocument` (`.xopp`).

2. **Render pages** -- Each page is rendered to a 150 DPI grayscale image via matplotlib using the stroke coordinates.

3. **Run HTR** -- `compute_predictions()` dispatches on the `--pipeline` argument to one of these implementations:

    - `2026-06-07_htr_pipeline_native` -- An in-house pipeline that loads our locally-trained ONNX models from HuggingFace Hub (`WordDetectorModel` + `SimpleHTRModel`, see `xournalpp_htr/inference_models.py`) and runs detection + per-word recognition. It replaced the external `htr_pipeline` library, which was removed in #125.
    - `2026-09-02_yolo_detector` -- Same structure, with the YOLO word detector (`YOLOWordDetectorModel`, see [word_detector_yolo](models/word_detector_yolo.md)) in place of `WordDetectorModel`. Best detector recall on the benchmark.
    - `2026-09-17_rf_detr_detector` -- Same structure, with the RF-DETR word detector (`RFDETRWordDetectorModel`, see [word_detector_rf_detr](models/word_detector_rf_detr.md)). Kept for reproducibility; it loses to YOLO on recall.
    - `2026-10-05_yolo_detector_beam_vocab` -- `2026-09-02_yolo_detector` with beam search decoding snapped to the nearest known word, using the word list published next to the SimpleHTR model (issue #120, see [simple_htr](models/simple_htr.md)). `2026-10-17_yolo_detector_simple_htr_ondb_beam_vocab` scores higher, but within noise.
    - `2026-10-17_yolo_detector_simple_htr_ondb` -- `2026-09-02_yolo_detector` with `SimpleHTROnDBModel` in place of SimpleHTR: the same network trained on IAM-DB plus IAM-OnDB strokes rendered like Xournal++ pages (issue #150, see [simple_htr_ondb](models/simple_htr_ondb.md)). Greedy decoding.
    - `2026-10-17_yolo_detector_simple_htr_ondb_beam_vocab` -- The same with beam search snapped to the nearest known word, like `2026-10-05_yolo_detector_beam_vocab`. Better than it on every benchmark metric, but the difference is within noise on 169 words.
    - `2026-11-23_online_word_detector_hub_simple_htr_ondb_beam_vocab` (default) -- `2026-11-03_online_word_detector_hub_simple_htr_ondb` with beam search snapped to the SimpleHTR word list (issue #178). Best pipeline without a server: R×(1−CER) 64.3%, exact recall 50.7%, ahead of OnlineHTR with the same decoding (see [online_htr](models/online_htr.md)).

    The crop-based pipelines render at 150 DPI, crop each detected word and recognise it independently (with `SimpleHTRModel` unless noted otherwise), so there is no cross-word context. Output is a dictionary mapping page indices to lists of predictions (text + bounding box coordinates in document units, see [ADR 005](ADRs/005_prediction_bounding_box_coordinate_system.md)).

### Step 3: Embed Text in PDF

`xio.write_predictions_to_PDF()` uses PyMuPDF to add text boxes to the temporary PDF from Step 1. Prediction coordinates are already in document units (72 DPI) as per ADR 005, so no conversion is needed here. Text is rendered invisibly (`render_mode=3`) by default, making the PDF searchable without visual clutter. In debug mode (`--show-predictions`), text and bounding boxes are drawn visibly.

## Module Structure

```
xournalpp_htr/
    cli.py           # CLI entry point (`xournalpp_htr`)
    installation.py  # Finds Xournal++ and installs the plugin
    download.py      # Fetches a pipeline's models
    doctor.py        # Health check
    shortcuts.py     # Orchestrates Steps 1-3
    documents.py     # .xoj/.xopp parsing (Document ABC, Page, Layer, Stroke)
    models.py        # HTR pipelines (compute_predictions, WordPrediction, CropRecorder)
    inference_models.py  # ONNX models loaded from HuggingFace Hub (detectors, SimpleHTRModel, SimpleHTROnDBModel)
    utils.py         # Argument parsing, xournalpp CLI export
    xio.py           # PDF I/O (PyMuPDF), benchmark/example loading (HuggingFace Hub)
    benchmark.py     # Benchmark logic (run_benchmark, precision/recall/CER, HTML report)
    crop_analysis.py # Per-word crop/network-input dump of a benchmark run

scripts/
    demo.py                   # Gradio web demo
    run_benchmark.py          # CLI to run benchmark against xournalpp_htr_benchmark dataset
                              #   (--html-report, --crop-analysis)
    analyze_beam_coverage.py  # Whether misread words are reachable by beam search

plugin/
    main.lua         # Xournal++ plugin
    config.lua       # Plugin configuration
```

## Key Data Structures

**Document model** (from `documents.py`):

- `Document` (ABC) -- holds `pages: list[Page]`, `DPI: int`, renders pages to images
    - `XournalDocument` -- for `.xoj` files
    - `XournalppDocument` -- for `.xopp` files
- `Page` -- `meta_data` (width, height), `background`, `layers: list[Layer]`
- `Layer` -- `strokes: list[Stroke]`
- `Stroke` -- `x: np.array`, `y: np.array`, `meta_data` (color, width, ...)

**Predictions** (from `models.py`):

```python
{
    page_index: [
        {"page_index": int, "text": str,
         "xmin": float, "xmax": float, "ymin": float, "ymax": float},
        ...
    ],
    ...
}
```

Bounding box coordinates are in **document units (72 DPI)**, matching the coordinate system
of stroke data in `Document`. Pipelines that render pages at a higher DPI internally must
convert their raw output before returning (see [ADR 005](ADRs/005_prediction_bounding_box_coordinate_system.md)).

## External Dependencies

| Dependency | Purpose |
|---|---|
| `xournalpp` (CLI) | Exports `.xoj`/`.xopp` to PDF (Step 1) when `--input-pdf` is not given |
| `beautifulsoup4` + `lxml` | Parses document XML |
| `matplotlib` | Renders pages to images for HTR |
| `opencv-python-headless` | Image loading and processing |
| `onnxruntime` | Runs word detection and text recognition models |
| `pyctcdecode` | Beam search CTC decoding (`2026-10-05_yolo_detector_beam_vocab`) |
| `scikit-learn` | DBSCAN clustering for line detection |
| `pymupdf` | Embeds text into PDF (Step 3) |
| `gradio` | Web demo UI (demo only) |
| `huggingface_hub` | Downloads models, the decoding vocabulary, benchmark and example files |
