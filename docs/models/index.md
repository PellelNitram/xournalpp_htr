# Models

Documentation for each model trained and shipped as part of Xournal++ HTR.
Each page covers setup, training, evaluation, export and inference for that
model.

- [WordDetector](word_detector.md) — word-level bounding-box detector
  (reimplementation of
  [WordDetectorNN](https://github.com/githubharald/WordDetectorNN)).
- [SimpleHTR](simple_htr.md) — word-level text recognition
  (reimplementation of
  [SimpleHTR](https://github.com/githubharald/SimpleHTR)).
- [WordDetectorYOLO](word_detector_yolo.md) — YOLO-based word-level
  bounding-box detector (fine-tuned
  [YOLOv8](https://github.com/ultralytics/ultralytics)).
- [WordDetectorRFDETR](word_detector_rf_detr.md) — RF-DETR-based word-level
  bounding-box detector (fine-tuned
  [RF-DETR](https://github.com/roboflow/rf-detr)).
- [WordDetectorOnline](word_detector_online.md) — stroke-based word detector
  that groups pen strokes into words (boosted trees, trained on IAM-OnDB).
- [SimpleHTR-OnDB](simple_htr_ondb.md) — SimpleHTR retrained on IAM-OnDB
  strokes rendered like Xournal++ pages, alone and combined with IAM-DB.
- [OnlineHTR](online_htr.md) — stroke-based BiLSTM-CTC recogniser on `(dx, dy, n)`
  features (port of [OnlineHTR](https://github.com/PellelNitram/OnlineHTR)),
  trained on IAM-OnDB lines and words; training only, its pipelines were removed.
- [TrOCR](trocr.md) — Microsoft's pretrained word-level text recognition,
  evaluated against SimpleHTR; removed, as it cannot run in the binary.
- [PP-OCRv5](pp_ocrv5.md) — PaddlePaddle's pretrained text recognition and
  detection, run as ONNX through `rapidocr`; removed, as it cannot run in the binary.
- [LFM3-VL-2B](lfm3_vl.md) — Liquid AI's pretrained vision-language model, as
  word recogniser and page reader through a `llama-server`; removed, as it
  cannot run in the binary.
- [Indra](indra.md) — Datalab's pretrained whole-page reader (line detection and
  recognition), run as ONNX through `indra-ocr`; removed, as it cannot run in the binary.

New models added in the future should follow the same structure: a page under
`docs/models/<model_name>.md` linked from this index and from the `Models`
section of the navigation. The source lives in
`xournalpp_htr/training/<model_name>/` with a lean `README.md` that refers
back to its docs page.

## Conventions for new models

These conventions apply to every model under `xournalpp_htr/training/<model_name>/`
and its docs page. They exist so that training, export, inference and
documentation stay uniform across models. See the
[WordDetector page](word_detector.md) as a reference example.

### Source layout

- Per-model code lives in `xournalpp_htr/training/<model_name>/`.
- Reusable code lives in `xournalpp_htr/training/shared/` (base deps only,
  so they remain importable in the lean inference install).
- The HF-Hub-backed inference class lives in `xournalpp_htr/inference_models.py`
  and is exposed as `XxxModel.from_pretrained()`, returning typed outputs. No
  `transformers` dependency — inference is uniform across all custom models
  (see ADR 003 for the pipeline contract: word-level boxes *and*
  transcriptions).
- Training deps are gated behind a per-model `uv` extra named
  `training-<model-name>`. The base install stays lean (ADR 006).
- Demos are local Gradio apps invoked via `python -m
  xournalpp_htr.training.<model_name>.demo`, not HF Spaces (ADR 007).

### Training, export and publish workflow

- Configure via Hydra.
- Call the actual training script in a `run_training.sh` bash script.
- Store experiments under `experiment/<experiment>/<run>` inside
  the model folder.
- In each run's output folder, store TensorBoard logs, the trained model
  and its config.
- I want to inspect the best model visually with the Gradio `demo.py`.
- I want to export the model to ONNX and `config.json` via `export.py`
  to be able to load it in the inference code after uploading to HF-Hub.
  The export script should take `--checkpoint`, `--output-dir` and
  `--export` flags.
- Validate the ONNX export against PyTorch checkpoint with a Jupyter notebook.
  I am reviewing the notebook manually.
- Upload the ONNX model via `export.py --upload` after validation passes.

### HuggingFace artifact naming

- Model repo: `PellelNitram/xournalpp-htr-<model-name>`.
- Dataset repo: `PellelNitram/xournalpp_htr_<dataset>`.

### Required docs sections

Each `docs/models/<model_name>.md` page should contain, in order:

1. Short intro (what the model does, source link, ADR refs).
2. **GPU training setup** — step-by-step from clone → install → dataset →
   train → eval → demo → export → validate → upload.
3. **Inference** — minimal `from_pretrained()` usage example.
4. **Best model** — checkpoint path, key metric and experiment reference of
   the current overall best performing model. Update this section whenever a
   new experiment beats the previous best.
5. **Experiments** — log of training experiments, newest first, using the
   template below.
6. **Current status** — what is implemented, known issues.
7. **Outlook** — planned follow-ups.

### Experiments log template

```
### <date> — <short title>

- **Hypothesis:** what question this experiment is meant to answer.
- **Setup:** dataset split, config overrides, code revision (commit hash).
- **Command:** the exact training/eval command used.
- **Results:** key metrics, path to artefacts under `experiments/`,
  TensorBoard run name.
- **Best model:** checkpoint path and metric value of the best performing
  model from this experiment (e.g. `experiments/exp1/run3/best.ckpt —
  CER 4.2%`). If this is the overall best model across all experiments,
  note that explicitly.
- **Conclusion:** what was learned and what to try next.
```
