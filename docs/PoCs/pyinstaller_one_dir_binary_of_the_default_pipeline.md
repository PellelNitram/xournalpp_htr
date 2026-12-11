# PyInstaller one-dir binary of the default pipeline

- Date: 2026-12-06
- Author: Martin Lellep (@PellelNitram)
- Related Issue: [#184](https://github.com/PellelNitram/xournalpp_htr/issues/184) (ADR 009, work package 1b)
- Plan: [ADR 009](../ADRs/009_distribution_via_prebuilt_binary_and_curl_installer.md), [Release contents](../ADRs/009_distribution_via_prebuilt_binary_and_curl_installer.md#release-contents) and open question 2
- Supersedes for this purpose: [Simplify Installation with a Single-File Executable](simplify_installation_with_single_file_executable.md), which used `htr_pipeline` and `--onefile`

## Question

Does a PyInstaller one-dir binary of the new default pipeline
(`2026-11-23_online_word_detector_hub_simple_htr_ondb_beam_vocab`) run on a clean
Linux system without Python, without `torch`, and how large and fast is it?

## Result

**Yes.** The binary runs in a clean container without Python, writes a
searchable PDF whose text layer is identical to the one from a normal Python
run, and `torch` (and `transformers`) are not bundled: the default pipeline
needs the base dependencies only. It is big, though: **542 MB** unpacked,
**235 MB** as `tar.gz`, **301 MB** as `zip`.

| Measure | Value |
|---|---|
| Unpacked size | 542 MB (952 files, 76 entries in `_internal/`) |
| Archive size | 235 MB `tar.gz`, 301 MB `zip` |
| Startup (`--help`, which imports everything) | 3.0 to 4.1 s, three runs |
| End to end, first run (empty HF cache, downloads 18 MB of models) | 7.9 s |
| End to end, models cached | 4.8 to 5.8 s, three runs |
| `torch` / `transformers` bundled | no |
| Highest glibc symbol required by the bundle | `GLIBC_2.28` |

Times are wall-clock for one container run on one machine, so they include
container and `Xvfb` start (about half a second) and the Xournal++ export. Use
them as orders of magnitude. The test document is
`data/2024-07-26_minimal.xopp` (one page, 23 words).

The first run downloads 18 MB of models: the stroke-based word detector,
SimpleHTR-OnDB and its word list, from the HF Hub into `HF_HOME`.

### Where the size comes from

Largest entries of `_internal/`, MB:

| Entry | MB | Note |
|---|---|---|
| `pymupdf` | 105 | of which `pymupdf/layout` 50 and `libmupdf` 35 |
| `cv2` + `opencv_python_headless.libs` | 64 + 63 | with `opencv-python` instead of `-headless`: 69 + 91 |
| `scipy` + `scipy.libs` | 43 + 30 | |
| `numpy.libs` | 37 | OpenBLAS |
| `onnxruntime` | 35 | |
| `libpython3.11` | 21 | |
| `sklearn`, `pandas`, `matplotlib` | 17, 17, 17 | |
| `pillow.libs` | 15 | |
| `hf_xet` | 11 | |

`scipy` and `scikit-learn` come in through `training/shared/postprocessing.py`,
which `inference_models.py` imports. `pytest`, `pre-commit`, `testcontainers`
and the other development-only base dependencies are not bundled, because
nothing imports them.

## Findings

1. **`tkinter` must be excluded** (`excludes=['tkinter']` in the spec). With a
   display, matplotlib picks its Tk backend, which is not in the bundle, and the
   run fails with `No module named 'PIL._tkinter_finder'`. The plugin starts the
   binary from inside a GUI session, so a display is always set there. With
   `tkinter` excluded matplotlib falls back to Agg and no code change is needed.
   (The old spec avoided this with a `PIL._tkinter_finder` hidden import and
   bundled Tcl/Tk.) Setting `MPLBACKEND=Agg` also works.
2. **Use `opencv-python-headless`.** `opencv-python` needs `libGL.so.1`, which
   a clean container lacks (PyInstaller's build log shows `cv2` failing to
   import in the builder), and bundles Qt plugins. The headless wheel saved
   42 MB together with the `tkinter` exclusion and ran in the clean container.
   `pyproject.toml` still lists `opencv-python`; switching is part of WP 3
   (slim dependencies).
3. **A child `xournalpp` breaks inside the bundle.** PyInstaller puts
   `_internal/` on `LD_LIBRARY_PATH`; the bundled `libstdc++` (from the build
   image) is older than the one the system `xournalpp` needs, and the call
   `xournalpp <file> -p <out>` in `utils.export_to_pdf_with_xournalpp` fails
   with `GLIBCXX_3.4.29 not found`. This disappears with WP 3, where the plugin
   renders the PDF and the binary never starts `xournalpp`. It matters only for
   the developer-mode path (`--xournalpp`): restore `LD_LIBRARY_PATH` from
   `LD_LIBRARY_PATH_ORIG` for the child. The PoC used a wrapper script named
   `xournalpp` earlier on `PATH` that does exactly this.
4. **No hidden imports and no data files are needed** for the default pipeline.
   The `datas` entry for `htr_pipeline` is gone from `run_htr.spec`.
5. **Which distro it runs on.** Built on Ubuntu 20.04 (glibc 2.31, Python 3.11
   from `uv`). It ran in clean Ubuntu 22.04 (glibc 2.35, with Xournal++ 1.1.1
   and `Xvfb`) and in clean Ubuntu 20.04 (glibc 2.31, with a stub
   `xournalpp`, because 20.04 does not ship one; the pipeline code ran fully).
   The highest glibc symbol in the whole bundle is 2.28, so Debian 10 and
   RHEL 8 level systems should work; not tested. Building on the oldest
   supported distro is what keeps this true: wheels and the interpreter
   bring their own requirements.
6. **`hf_xet` is bundled but not found.** `huggingface_hub` printed "Xet
   Storage is enabled for this repo, but the 'hf_xet' package is not
   installed" and fell back to plain HTTP, because the package metadata is not
   in the bundle. Harmless for 18 MB of models; either drop `hf_xet` (11 MB) or
   add `copy_metadata('hf_xet')` to the spec.
7. **`pymupdf` 2.x ships a 50 MB `layout` module** that we do not use.
   `excludes=['pymupdf.layout']` had no effect (the files are collected as
   package data), so this needs a hook or pinning an older `pymupdf`; not
   pursued.
8. **The `xvfb-run` wrapper needs an init process in a container.** Run it with
   `docker run --init`; once it hung as PID 1 after the program had finished.

## Recommendation

Go ahead with a PyInstaller one-dir build. Carry these into the later work
packages:

- WP 3 (slim dependencies): `opencv-python-headless`; consider dropping
  `scipy`/`pandas`/`scikit-learn` from the inference path (about 150 MB), and
  `hf_xet` or its metadata.
- WP 4 (CI): build on Ubuntu 20.04 or similar; keep `excludes=['tkinter']`; run
  the smoke test in a container without Python.
- Size: expect a release asset of roughly 235 to 300 MB. Models are separate
  and small (18 MB for the default pipeline).
- Not covered here: Windows (WP 8), `aarch64`, and the `--input-pdf` path
  (WP 3), so the run above still used `xournalpp -p` in the container.

## Method

Builder image (Ubuntu 20.04, base dependencies only, no `torch`):

```dockerfile
FROM ubuntu:20.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates binutils
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /src
COPY src/ /src/           # pyproject.toml, uv.lock, README.md, xournalpp_htr/
RUN uv venv --python 3.11 /venv && VIRTUAL_ENV=/venv uv pip install . pyinstaller
```

Build, with the headless OpenCV wheel swapped in:

```bash
uv pip uninstall opencv-python && uv pip install opencv-python-headless "numpy<2"
pyinstaller --noconfirm xournalpp_htr/run_htr.spec     # about one minute
```

The spec (`xournalpp_htr/run_htr.spec`; `*.spec` is in `.gitignore`, so the file
is not tracked and is reproduced here):

```python
# -*- mode: python ; coding: utf-8 -*-
# One-dir build of the CLI entry point (ADR 009, PoC 1b). Build from the
# repository root with the base dependencies installed:
#
#     pyinstaller xournalpp_htr/run_htr.spec
#
# Models are not bundled; they are downloaded from the HF Hub on first use.


a = Analysis(
    ['run_htr.py'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='run_htr',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name='run_htr',
)
```

Run image: `ubuntu:22.04` with `xournalpp xvfb xauth ca-certificates`, no
Python, unprivileged user. The bundle is mounted read-only:

```bash
docker run --rm --init -v dist/run_htr:/app:ro -v work:/work -e HF_HOME=/work/hf \
    -e PATH=/wrap:$PATH image \
    xvfb-run -a /app/run_htr -if /work/in.xopp -of /work/out.pdf
```

`/wrap/xournalpp` is the wrapper from finding 3. The text layer of the result was
compared with the PDF from a normal Python run of the same pipeline
(`write_predictions_to_PDF`, PyMuPDF words and boxes): identical. The Ubuntu
20.04 run used a stub `xournalpp` that copies a PDF exported earlier, and
its text layer matched the 22.04 run. glibc requirements came from `objdump -T`
over the 284 shared objects.

## Not tested

Windows and macOS, `aarch64`, distros other than Ubuntu 20.04 and 22.04, a
system without `Xvfb` (this needs WP 3), and the other pipelines in the binary.

## Verified later (2026-12-11)

WP 3 to WP 6 resolved the findings above and checked the released binary:

| Finding | Resolution |
|---|---|
| 1. `tkinter` | Excluded in `xournalpp_htr.spec`. |
| 2. OpenCV | The package depends on `opencv-python-headless`. |
| 3. Child `xournalpp` and `LD_LIBRARY_PATH` | Restored from `LD_LIBRARY_PATH_ORIG` for the child. The plugin renders the PDF itself and passes `--input-pdf`, so the binary rarely starts `xournalpp`. |
| 4. Hidden imports, data files | Still none needed. |
| 6. `hf_xet` | Left out of the binary, with Xet downloads disabled. |
| 7. `pymupdf` layout module | Still bundled (WP 10, [#199](https://github.com/PellelNitram/xournalpp_htr/issues/199)). |

The binary is now 458 MB unpacked and 183 MB as zip. Every CI build runs it with
`--input-pdf` in a clean Ubuntu 20.04 container without Python, Xournal++ and a
display, so "a system without `Xvfb`" is covered. The released `2026.12.1` ran in
clean Ubuntu 20.04 and 22.04 containers and in real Xournal++ (native 1.3.7,
Flatpak and snap 1.3.8). Still untested: Windows and macOS, `aarch64`, other
distros, and the other pipelines in the binary.
