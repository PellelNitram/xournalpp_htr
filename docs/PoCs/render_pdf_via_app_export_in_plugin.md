# Render the PDF via `app.export` in the plugin

- Date: 2026-12-06
- Author: Martin Lellep (@PellelNitram)
- Related Issue: [#183](https://github.com/PellelNitram/xournalpp_htr/issues/183) (ADR 009, work package 1a)
- Plan: [ADR 009, Xournal++ dependency](../ADRs/009_distribution_via_prebuilt_binary_and_curl_installer.md#xournal-dependency)

## Question

Today the Python code calls `xournalpp <file> -p <out.pdf>` from `$PATH`
(`utils.export_to_pdf_with_xournalpp`). ADR 009 proposes that the plugin renders
the PDF itself with the Lua API (`app.export`) and hands it to the binary via
`--input-pdf`. Does `app.export` produce a PDF that the pipeline can use as well
as the one from `xournalpp -p`?

## Result

**Yes. Use `app.export`; the configured-path fallback is not needed.**

| Check | Result |
|---|---|
| Page count and page size | Identical to `xournalpp -p` |
| Rendering at 150 dpi | Pixel-identical (max difference 0) |
| PDF backgrounds | Page sizes and background text preserved |
| `write_predictions_to_PDF` | Text layer identical (words and boxes) |
| Modified, unsaved document | Export contains the in-memory edits; the file on disk is untouched |
| New untitled document | Works (`xoppFilename` is `''`) |

Page count, page size and rendering were checked on every document below, with
Xournal++ 1.3.7 (`xournalpp -p` as reference, `app.export` under test) and 1.3.8
(`app.export` against the same 1.3.7 reference). The text layer was checked on
the first three documents with 1.3.7. The modified and untitled cases were
checked with 1.3.8 only.

| Document | Pages | Page size | Background |
|---|---|---|---|
| `2024-07-26_minimal.xopp` | 1 | Letter | ruled |
| `empty_and_not_empty.xopp` | 2 | A4 | ruled |
| `written_w_touchpad.xopp` | 1 | A4 | ruled |
| synthetic `.xopp` with strokes | 2 | A4 portrait, Letter landscape | imported PDF with text |

The first three are from the HF dataset `PellelNitram/xournalpp_htr_examples`.
The text-layer check ran the default pipeline on these three.

## Versions

- Tested: Xournal++ **1.3.7** (PPA package, Ubuntu 22.04) and **1.3.8**
  (x86_64 AppImage), the two most recent releases at the time.
- Minimum version: the changelog lists the plugin export API and the `Export`
  plugin under 1.2.0. Older versions were not tested; users who want the plugin
  can update Xournal++.

## Notes for the implementation (WP 3)

- `app.export` cannot be called while the plugin initialises (`initUi`): the
  document is not loaded yet and Xournal++ crashed in the test. Call it from the
  menu callback, as `run()` in `plugin/main.lua` does.
- The export runs inside the GUI process and blocks until it is done.
- The plugin's existing "save first" check stays: the pipeline needs the
  `.xopp` path as well, and untitled documents have none.
- Not covered here: Flatpak/snap (PoC 1c, [#185](https://github.com/PellelNitram/xournalpp_htr/issues/185)) and Windows
  ([#191](https://github.com/PellelNitram/xournalpp_htr/issues/191)).

## Method

Throwaway plugin, registered like the real one (menu entry in `initUi`, work in
the callback):

```lua
function initUi()
  app.registerUi({["menu"] = "POC export", ["callback"] = "run", ["accelerator"] = "<Control>F1"})
end

function run()
  app.export({["outputFile"] = "/path/to/out.pdf"})
  os.exit(0)
end
```

The reference PDF came from `xournalpp <file>.xopp -p ref.pdf`. For each
document the two PDFs were compared with PyMuPDF (page count, page rectangles,
pixmaps at 150 dpi). The predictions of the default pipeline were then written
into both PDFs with `write_predictions_to_PDF` and their text layers compared.

To run the GUI without a display, the test used a nested X server (Xephyr) with
`GDK_BACKEND=x11`, a throwaway `XDG_CONFIG_HOME` and a synthetic click on the
plugin's menu entry (XTEST). With the 1.3.8 AppImage, `GTK_IM_MODULE` has to be
set to `gtk-im-context-simple`, because the system's `uim` input-method module
makes it exit; this matters for CI, not for users.

## Not tested

Background modes other than the default, `progressiveMode`, and Xournal++
versions before 1.3.7.

## Verified later (2026-12-11)

WP 3 put `app.export` into the plugin. With the released build `2026.12.1` the
plugin was run from its menu entry in a real Xournal++ 1.3.7 (native, nested X
server) and wrote a searchable PDF whose search hits sit on the right words. It
also worked in Flatpak and snap Xournal++ 1.3.8
([PoC 1c](flatpak_and_snap_xournalpp_calling_the_binary.md#verified-later-2026-12-11)),
and by hand on a new note and an older, longer document.
