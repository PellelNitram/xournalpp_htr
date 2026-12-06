# ADR 009 – Distribute via Prebuilt Binary and `curl | bash` Installer

- Date: 2026-11-23
- Status: Proposed
- PRD: None
- Drivers: Martin Lellep ([@PellelNitram](https://github.com/PellelNitram/))
- Deciders: Martin Lellep ([@PellelNitram](https://github.com/PellelNitram/))

## Context

Installing `xournalpp_htr` today means cloning the repo, running
`INSTALL_LINUX.sh` (git clone of `HTRPipeline`, a Dropbox model download,
`uv sync`, `xournalpp-htr-configure`) and hand-editing `plugin/config.lua`.
This is Linux-only and too heavy for non-developers. The milestone
[Installation](https://github.com/PellelNitram/xournalpp_htr/milestone/3) aims
to replace this with a download-and-run experience built by CI.

Existing facts this plan builds on:

- The Lua plugin (`plugin/main.lua`) already shells out via `os.execute` to
  `python_executable run_htr.py -if <xopp> -of <pdf>`, so switching to a binary
  is a small change.
- The [PyInstaller PoC](../PoCs/simplify_installation_with_single_file_executable.md)
  already produced a working Linux binary (then with bundled `htr_pipeline`
  models).
- The native pipeline has reached parity, which lifts the condition of
  [ADR 008](008_keep_htr_pipeline_until_native_parity.md):
  `2026-11-23_online_word_detector_hub_simple_htr_ondb_beam_vocab` (stroke-based
  word detector + SimpleHTR-OnDB, beam search + word list) is the current best
  pipeline (see [OnlineHTR](../models/online_htr.md)). **It becomes the
  default pipeline of the binary and `htr_pipeline` is dropped** (#125).

## Decision

1. **Ship a prebuilt binary per OS** (PyInstaller, one-dir mode), containing
   the CLI (`xournalpp_htr`) and the code of all ONNX/numpy pipelines. Models are
   not bundled: they are downloaded from the HF Hub on first use and cached.
2. **Build it in GitHub Actions** with an OS matrix (Linux first, then
   Windows). Releases use CalVer `YYYY.MM.PATCH` (e.g. `2026.12.0`, hotfix
   `2026.12.1`), computed by CI. See [CI/CD flow](#cicd-flow).
3. **Install via one command**:
   `curl -fsSL https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.sh | bash`
4. **The plugin calls the binary**, not Python. `config.lua` is written by
   `xournalpp_htr setup`, which the installer calls.
5. **Two modes only**: *user* (binary, nothing else) and *developer*
   (clone + `uv sync`, as today). A separate "model developer" mode is just
   developer mode plus training extras (see ADR 006).
6. **Platform order**: Linux, then Windows (PowerShell `install.ps1`). macOS
   only once requested in a GitHub issue.
7. **One entry point, `xournalpp_htr`, with subcommands** replaces
   `run_htr.py` and `xournalpp-htr-configure` (see
   [Command-line interface](#command-line-interface)).

## Final setup

### Command-line interface

The binary (and, in developer mode, the installed package) exposes a single
command with subcommands:

| Subcommand | Does | Replaces |
|---|---|---|
| `xournalpp_htr run -if <xopp> -of <pdf> [-p <pipeline>] [--input-pdf <pdf>]` | Produce the searchable PDF; what the plugin calls. `--xournalpp <command>` only if the [fallback](#xournal-dependency) is needed | `run_htr.py` |
| `xournalpp_htr setup` | Find the Xournal++ plugin directory (native, Flatpak, snap; `--plugin-dir` to override), copy the plugin there and write `config.lua` pointing at this binary. Re-runnable, e.g. after switching Xournal++ packaging. `setup --remove` deletes the plugin folder again (used by `--uninstall`) | `xournalpp-htr-configure` |
| `xournalpp_htr doctor` | Health check: binary version and commit SHA, plugin dir and files, `config.lua` paths, Xournal++ found and version (≥ 1.2 for `app.export`), HF Hub reachable, model cache. Prints what is wrong and how to fix it; first thing to ask for in a bug report | — |

`setup` and `doctor` share the detection code. New subcommands can be added
later without new entry points; `benchmark` is planned as WP 9.

### Release contents

Assets of each release:

```
xournalpp-htr-<os>-<arch>.zip  # one per OS
├── xournalpp_htr/             # PyInstaller one-dir bundle
│   ├── xournalpp_htr          # entry point (xournalpp_htr.exe on Windows)
│   └── _internal/...          # libs (models are downloaded on first use)
└── plugin/                    # copied into Xournal++ by `xournalpp_htr setup`
    ├── main.lua
    └── plugin.ini
SHA256SUMS                     # checksums of the zips, checked by install.sh
install.sh                     # (install.ps1 once Windows is supported)
```

`config.lua` is not shipped; `setup` writes it.

PyInstaller bundles code, interpreter and libraries in one of two forms.
*One-dir* (`--onedir`, default) produces a folder with the executable and an
`_internal/` subfolder of libraries; it starts fast because everything is
already on disk. *One-file* (`--onefile`) packs everything into a single
executable that extracts itself to a temporary folder on every launch, which
is slower and more often flagged by Windows antivirus. Since the release is a
zip installed by a script anyway, the folder costs nothing, so we use one-dir.

PoC 1b built and ran such a bundle on a clean Ubuntu 22.04 and 20.04 container;
see the [results](../PoCs/pyinstaller_one_dir_binary_of_the_default_pipeline.md)
for size, startup time and the build settings it needs (e.g. `tkinter` excluded).

### What `install.sh` does

`install.sh` is kept thin: it only fetches the binary, and all configuration
lives in `xournalpp_htr setup` (same split as
[fizzy-cli](https://github.com/basecamp/fizzy-cli)):

1. Detect OS and architecture; pick the matching zip.
2. Download zip and checksum from the release, verify SHA256.
3. Unpack to `~/.local/share/xournalpp-htr/<version>/`, symlink `current`.
   (Snap Xournal++ cannot execute from this hidden folder; see
   [PoC 1c](../PoCs/flatpak_and_snap_xournalpp_calling_the_binary.md) for what
   `setup` has to do for snap.)
4. Run `xournalpp_htr setup` (finds the plugin directory, copies the plugin,
   writes `config.lua`; see [Command-line interface](#command-line-interface)).
5. Print a success message and the shortcut (`Ctrl+F1`).

Configuration logic is Python, so it is unit-testable, shared with `doctor`,
and identical on Windows, where `install.ps1` is an equally thin download
script. `--uninstall` stays in the install script, since a running Windows
executable cannot delete itself.

Each release ships its own `install.sh`, and CI writes that release's version
into it when publishing. A script therefore always installs the release it
was downloaded from, and the URL alone picks the version:

| URL | Installs |
|---|---|
| `.../releases/latest/download/install.sh` | Latest stable release |
| `.../releases/download/2026.12.0/install.sh` | Exactly `2026.12.0` |
| `.../releases/download/nightly/install.sh` | Current `nightly` |

The different URL shapes are GitHub's, not ours: a specific release's file is
at `releases/download/<tag>/<file>`, while `releases/latest/download/<file>` is
a special GitHub redirect: GitHub answers it with an HTTP redirect to
`releases/download/<latest tag>/<file>`, where *latest* is the newest release
that is neither a draft nor a pre-release. Only the redirect gives a URL that never changes yet always
installs the newest release.

There is no `--version` flag. Flags:

- `--plugin-dir <path>`: passed on to `setup`.
- `--uninstall`: runs `xournalpp_htr setup --remove`, then deletes
  `~/.local/share/xournalpp-htr/`.
- `--from-zip <path>`: install a local zip instead of downloading one (used
  by `make install-local` and the CI install test).

**Why not serve `install.sh` from `master`** (as fizzy-cli does, with one URL
that always fetches the latest release)? With monthly releases, the script on
`master` and the latest release can disagree for weeks. Example: on Dec 5 a
PR renames the archive from `.zip` to `.tar.gz` and updates `install.sh` on
`master` to match. The latest release, `2026.12.0`, still only has the `.zip`
until `2027.01.0` on Jan 1, so every install in between fails with a 404.
A script attached to its release always matches that release's files.
fizzy-cli can afford `master` because it ships a single binary whose archive
name follows a fixed GoReleaser pattern and it releases often, so such a
mismatch rarely arises and is short-lived.

### CI/CD flow

Every trigger runs the same build job per OS: `pyinstaller xournalpp_htr.spec`,
smoke test, zip. The smoke test runs the built binary on a fixture and
checks that it exits cleanly and writes a PDF with a text layer. The fixture
is `data/2024-07-26_minimal.xopp` from the HF dataset
[`PellelNitram/xournalpp_htr_examples`](https://huggingface.co/datasets/PellelNitram/xournalpp_htr_examples)
(already used by `tests/conftest.py`), plus the PDF Xournal++ renders from it,
which is added to the same dataset as `data/2024-07-26_minimal.pdf`. Nothing
is committed to the repo; CI downloads both pinned to a dataset revision. With
the PDF at hand the smoke test needs no Xournal++ (see
[Xournal++ dependency](#xournal-dependency)). A release (including `nightly`)
is only published if all [automated checks](#automated-checks-instead-of-manual-testing)
pass.

| Trigger | Result | Audience |
|---|---|---|
| Pull request | Build + automated checks, zip as workflow run artifact | Review |
| Push to `master` | Same, plus overwrite the rolling `nightly` pre-release | Testing on own machines |
| Monthly cron (1st of the month) | If commits since the last tag: compute next CalVer, tag, publish Release | Users |
| Manual button (`workflow_dispatch`) | Same as cron, on demand (hotfixes) | Users |

- **Workflow run artifacts** live on the run page (Actions tab), need a GitHub
  login, expire after 90 days and have no stable URL, so they are for
  development only.
- **Version computation**: find the latest `YYYY.MM.*` tag; same month →
  bump PATCH, new month → `YYYY.MM.0`. Cron and button share this logic.
- **Tracing a release back to its code**: a GitHub Release is always bound to
  a git tag. The release job creates the tag `2026.12.0` on the exact commit
  it built, so `git checkout 2026.12.0` restores that code.
- **Version inside the binary**: before PyInstaller runs, the build writes the
  version and commit SHA into `xournalpp_htr/_version.py` (or `hatch-vcs`
  derives it from the git tag). `xournalpp_htr --version` and `doctor` print
  e.g. `2026.12.0 (a1b2c3d)`, so bug reports name the exact build. For
  `nightly`, whose tag moves on every push, this SHA (also in the release
  notes) is the only stable link to the code.

### The `nightly` pre-release

*Pre-release* and *nightly* are not two kinds of release. *Pre-release* is a
checkbox GitHub offers on any release. It has two effects: the release page
shows a "Pre-release" badge, and GitHub never treats it as the *latest*
release. Since the user install command uses `releases/latest/...`, it
resolves to the newest monthly or hotfix release, even when `nightly` was
updated more recently. *`nightly`* is the name of the one release of ours
that has this checkbox set. Monthly and hotfix releases never set it.

**Purpose.** Monthly releases are the only builds users get. `nightly` closes
the gap between "merged to `master`" and "released":

- Test the latest `master` exactly as a user would (real `install.sh`, real
  zip, real plugin) on the Linux and Windows machines, when wanted (e.g.
  after risky merges).
- Hand a fix to someone who reported a bug without waiting up to a month or
  cutting a hotfix release.
- Workflow run artifacts cannot do this: they need a login, expire, have no
  stable URL and are not what `install.sh` downloads.

**How it works.** On every push to `master` whose build and automated
checks pass, CI:

1. Moves the git tag `nightly` to the new commit (force-update).
2. Replaces all assets of the GitHub Release `nightly` (zips, `SHA256SUMS`,
   `install.sh`) with the fresh ones, keeping it marked as *pre-release*.
3. Writes the commit SHA and build date into the release notes, so a bug
   report against `nightly` names the exact commit.

There is always exactly one `nightly`, never a history of them. Its URL is
stable, `.../releases/download/nightly/install.sh`; `releases/latest` ignores
pre-releases, so the user curl command never installs it. Install it with:

```bash
curl -fsSL https://github.com/PellelNitram/xournalpp_htr/releases/download/nightly/install.sh | bash
```

Re-running the normal install command switches back to the stable release.

### Local execution

CI logic lives in `Makefile` targets and scripts, and the workflow YAML only
calls them (thin workflows). The same commands run locally on the Linux and
Windows machines:

| Target | Does |
|---|---|
| `make build-binary` | `pyinstaller xournalpp_htr.spec` + zip into `dist/` |
| `make smoke-test-binary` | Run the built binary on the `.xopp` + PDF fixture |
| `make install-local` | `install.sh --from-zip dist/<zip>` (no download) |
| `scripts/next_calver.sh` | Print the next CalVer tag (dry run of the release logic) |

Only the publishing steps (tagging, uploading release assets) need GitHub and
stay CI-only.

Debugging the workflow YAML itself locally is out of scope for this ADR.
[`act`](https://github.com/nektos/act) could replay the Linux workflows in
Docker if that need comes up later (it cannot emulate Windows runners).

### Development life cycle

```
merge to master ──► nightly updated ──► automated checks (+ optional manual test)
                                          │
                       ┌──────────────────┴──────────────────┐
                    all good                        bug in released version
                       │                                     │
          1st of month: cron publishes      fix ──► merge ──► nightly ──► verify
          YYYY.MM.0 (if anything changed)                     │
                                             manual button publishes YYYY.MM.(N+1)
```

1. Every merge to `master` updates `nightly`.
2. Every `nightly` build passes the automated checks below. Manual testing
   on the Linux and Windows machines is optional (e.g. after risky merges);
   releases must be safe without it.
3. On the 1st of the month the cron publishes `YYYY.MM.0` if anything was
   merged since the last release.
4. If a bug in the current release is serious enough not to wait: fix it,
   merge, verify the fix on `nightly`, then press the manual button. It runs
   the same workflow as the cron and publishes the next PATCH, e.g.
   `2026.12.1`.

Monthly and hotfix releases are the same workflow with a different trigger,
so there is only one release path to maintain.

### Automated checks instead of manual testing

Since nightlies will rarely be tested by hand, the release gate is automated.
Each check runs on every OS of the matrix:

| Check | Catches | Runs on |
|---|---|---|
| Smoke test (fixture above) | Binary does not start, missing libs or models, broken CLI | Every build |
| Install test: `install.sh --from-zip` (later `install.ps1`) on the clean runner, check plugin files, `config.lua` and binary path, run `xournalpp_htr doctor`, then `--uninstall` | Broken installer or `setup`, wrong paths | Every build |
| `luac -p` on the plugin | Lua syntax errors | Every build |
| Quality gate: see below (from WP 9) | Silent accuracy regressions | Release workflow (and `nightly`) |

**Quality gate.** The benchmark dataset `xournalpp_htr_benchmark` will grow,
and a lower score on a larger dataset is not a regression. The gate therefore
never compares against a stored score, but against the previous release on
the same data:

1. Download the previous release's binary via its fixed URL (the gate is
   skipped for the very first release).
2. Run it and the candidate on the current benchmark revision.
3. Fail if the candidate's recall × (1 − CER) is more than a set margin below
   the previous release's.

Dataset shift affects both binaries equally. Cost: two benchmark runs. If
that is too slow or the old binary stops running on the CI image, fall back
to pinning the benchmark revision in the repo together with its baseline
score, and bump both deliberately when the dataset grows. Optionally, a
non-blocking warning flags scores below a loose absolute floor (e.g. 50%).

What stays untested automatically is the plugin running inside a real
Xournal++ (menu, `app.export`, file dialog). That code changes rarely; test it
by hand when it changes, on Linux and Windows:

1. Install the build under test (`nightly` or `make install-local`).
2. Open `2024-07-26_minimal.xopp` from `xournalpp_htr_examples` in Xournal++.
3. Run *Plugin → Xournal++ HTR* (`Ctrl+F1`) and save the output PDF.
4. Open the PDF, search for a word from the note and check that it is found
   and highlighted at the right place.

Automating this (e.g. `xvfb-run` + `xdotool`, or mocked Lua unit tests) is
possible but out of scope.

Should a bad release slip through anyway: every release stays installable via
its fixed URL (`.../releases/download/<previous version>/install.sh`), which
is the documented rollback, and the manual button ships the fix.

## User experience

**Install**

```bash
curl -fsSL https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.sh | bash
```

**Use**

1. Open Xournal++, write notes, save the document.
2. Menu *Plugin → Xournal++ HTR* (or `Ctrl+F1`).
3. Choose where to save; a searchable PDF is written there.

**Update** (re-running the install command installs the latest release over
the current one):

```bash
curl -fsSL https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.sh | bash
```

**Uninstall** (removes the plugin folder via `setup --remove` and
`~/.local/share/xournalpp-htr/`; the HF Hub model cache is left alone and
printed for manual removal):

```bash
curl -fsSL https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.sh | bash -s -- --uninstall
```

**Windows** (from WP 8): `curl | bash` does not work there (no `bash`; under
WSL it would install the Linux build, which the Windows Xournal++ cannot use).
The PowerShell equivalent, also used for updates:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.ps1 | iex"
```

`irm` downloads the script and `iex` runs it. The uninstall syntax for
`install.ps1` is settled in WP 8.

Prerequisite: Xournal++ ≥ 1.2 is installed, see below.

## Xournal++ dependency

Producing the searchable PDF needs a render of the `.xopp` as PDF. Today the
Python code calls `xournalpp <file> -p <out.pdf>` from `$PATH`
(`utils.export_to_pdf_with_xournalpp`). That breaks for the binary on Windows
(Xournal++ is rarely on `PATH`), for Flatpak/snap installs (the command is
`flatpak run com.github.xournalpp.xournalpp`) and in CI (no Xournal++, no
display).

**Proposal: the plugin renders the PDF, the binary only adds the text layer.**
The plugin runs inside Xournal++, which can export the open document itself
via the Lua API (`app.export`, Xournal++ ≥ 1.2). The plugin exports to a
temporary PDF and calls

```
xournalpp_htr run -if notes.xopp --input-pdf /tmp/xyz.pdf -of notes_searchable.pdf
```

- No Xournal++ path to find or configure on any OS or packaging.
- The smoke test runs on a `.xopp` + PDF fixture pair from
  `xournalpp_htr_examples`, so CI needs no Xournal++.
- Needs a new `--input-pdf` option; without it the CLI keeps calling
  `xournalpp` as today (developer mode, scripts).
- Verified in [PoC 1a](../PoCs/render_pdf_via_app_export_in_plugin.md): `app.export`
  produces the same PDF as `xournalpp -p` (Xournal++ 1.3.7 and 1.3.8), so the
  fallback below is not needed for this.
- **Demo**: the HF Space demo (`scripts/demo.py`) does not use the CLI or the
  plugin. It calls `utils.export_to_pdf_with_xournalpp` directly, with
  Xournal++ installed in its Docker image. That function stays, so the demo is
  unaffected by `--input-pdf` and needs no `--xournalpp` option. Confirm by
  building and running the demo image after the change.

**Fallback if `app.export` falls short: a configured path.**
`xournalpp_htr run` takes `--xournalpp <command>`; `xournalpp_htr setup` detects Xournal++ and writes
it into the plugin config, which the user can edit:

```lua
-- ~/.config/xournalpp/plugins/xournalpp_htr/config.lua
_M.htr_executable = "/home/me/.local/share/xournalpp-htr/current/xournalpp_htr/xournalpp_htr"
_M.xournalpp_executable = "xournalpp"                                     -- native, on PATH
-- _M.xournalpp_executable = "flatpak run com.github.xournalpp.xournalpp"  -- Flatpak
-- _M.xournalpp_executable = "/home/me/Apps/Xournal++.AppImage"            -- AppImage
-- _M.xournalpp_executable = [[C:\Program Files\Xournal++\bin\xournalpp.exe]]  -- Windows
```

## Work packages

| # | Work package | Notes |
|---|---|---|
| 0 | Make the best pipeline the default, drop `htr_pipeline` | First: PoC 1b needs the new pipeline |
| 0b | Remove pipelines that cannot run in the binary (need `torch`/`transformers` or a local export, e.g. TrOCR, OnlineHTR) and their extras | Never made ONNX/numpy-ready because their accuracy was subpar |
| 1a | PoC: plugin renders the PDF via `app.export`, same result as `xournalpp -p` | Decides the [Xournal++ dependency](#xournal-dependency) design |
| 1b | PoC: PyInstaller one-dir binary of the new default pipeline on a clean Docker image; size, startup time; verify that the default pipeline runs without `torch` and that `torch` is not pulled into the binary | Answers open question 2; the old PoC used `htr_pipeline` |
| 1c | PoC: Flatpak/snap Xournal++ calling a binary outside its sandbox | Lowest priority; failure means "native install required" or a Flatpak-specific path |
| 2 | Write PoC results into this ADR and mark it Accepted | Gate for 3 onwards |
| 2b | Single entry point `xournalpp_htr` with subcommands `run` (from `run_htr.py`), `setup` incl. `--remove` (from `configure.py`) and `doctor` | Before 3, so the CLI changes land in the new structure |
| 3 | `--input-pdf` option and plugin uses `app.export` (or, if PoC 1a fails, the fallback: `--xournalpp` option and `xournalpp_executable` in `config.lua`), slim user dependency set; confirm the demo still works | Also pass `_M.pipeline` from `config.lua` as `-p` (today `main.lua` ignores it, so users cannot select a pipeline) |
| 4 | CI workflow (Linux): build, smoke test, `luac -p`, run artifact; logic in `make` targets runnable locally; fixture PDF added to `xournalpp_htr_examples` | |
| 5 | `install.sh`: download, checksum, unpack, call `xournalpp_htr setup`, `--uninstall`, `--plugin-dir`, `--from-zip`; install test in CI | |
| 6 | Release jobs: monthly cron + manual button (CalVer), `nightly` pre-release, checksums, version + SHA embedded in the binary (`--version`) | Quality gate follows in WP 9 |
| 7 | Docs: install, update, uninstall commands in `installation_user.md` | Last for Linux |
| 8 | Windows build + `install.ps1` | After Linux is stable |
| 9 | `xournalpp_htr benchmark` subcommand (from `scripts/run_benchmark.py`) and the quality gate built on it | Last; releases until then ship without the gate |

The PoCs (1a–1c) come before the CI and installer work because each could
change the design; each takes hours, not days. The CalVer and `nightly`
workflows need no PoC: they are standard GitHub Actions with nothing
uncertain to test first.

Each row becomes one GitHub issue in the Installation milestone, titled
`[ADR009-WP<n>] <title>` (e.g. `[ADR009-WP1a] PoC: render the PDF via
app.export`). Existing
issues in the milestone predate this ADR; where one still fits it is reused,
otherwise it is closed:

| Issue | Verdict | Reason |
|---|---|---|
| #66 Define installation modes and code splitting | Close (with this ADR) | Modes decided in [Decision](#decision) item 5 |
| #67 Assess PyInstaller compatibility with mode split | Close | Replaced by PoC 1b, which tests the new pipeline instead |
| #68 Add plugin entry point install script | Close | Replaced by WP 2b + 5 (`install.sh` calls `setup`, which installs the plugin) |
| #69 Add HTR entry point run script | Close | Replaced by WP 2b (`xournalpp_htr run`) |
| #125 Replace `htr_pipeline` with local implementation | Keep | Is WP 0 |
| #147 Add curl installation line to docs | Keep | Is WP 7; its note (put it at the start of the docs) still applies |
| #180 Plan distribution via prebuilt binary and curl installer | Keep | This ADR; closes with WP 2 |

## Consequences

### Pros

- One command for users; no Python, uv, git or Dropbox download.
- Plugin and binary are versioned together and always in sync.
- Every push yields testable artifacts; releases are automatic (monthly,
  only if something changed) with a manual override.

### Cons

- Binary size (bundled libs) and per-OS build maintenance.
- The first run of each pipeline needs internet access to download its models.
- `curl | bash` requires trust; mitigated by version pinning, checksums and a
  short readable script.

## Open questions

1. ~~**Models**: bundle or download?~~ **Decided: download on first use**
   (see [Decision](#decision) item 1). Pipelines already fetch their models
   from the HF Hub and cache them (`inference_models.py`); this keeps the zip
   small and lets users pick any pipeline in the binary. Pipelines that cannot
   run in the binary are removed (WP 0b).
2. **Dependencies**: the default pipeline should run without `torch` (ONNX /
   numpy only), which keeps the binary small. Verified in
   [PoC 1b](../PoCs/pyinstaller_one_dir_binary_of_the_default_pipeline.md):
   `torch` is not bundled; the one-dir binary is 542 MB unpacked, 235 MB as
   `tar.gz`, so "small" needs slimming work in WP 3.
3. **Flatpak/snap Xournal++**: can the plugin execute a binary outside the
   sandbox? Answered by [PoC 1c](../PoCs/flatpak_and_snap_xournalpp_calling_the_binary.md):
   yes for both. Snap cannot execute from `~/.local/share/` (hidden folder), so
   `setup` must place the binary elsewhere for snap; Flatpak has no network by
   default, so `setup` pre-downloads the models or the user grants the network.
4. **Xournal++ dependency**: does `app.export` replace the `xournalpp -p`
   call, or is the configured-path fallback needed? Answered by PoC 1a: it
   replaces it, see the [PoC](../PoCs/render_pdf_via_app_export_in_plugin.md)
   and [Xournal++ dependency](#xournal-dependency).

## Alternatives

- **`pip`/`pipx install`**: requires Python (and a matching version) on the
  user's machine, which is exactly the burden this ADR removes.
- **Single-file PyInstaller binary** (`--onefile`): one file instead of a
  folder, but it is a self-extracting archive. Every launch first unpacks all
  bundled libraries (hundreds of MB) to a temporary folder and deletes them on
  exit, which adds seconds to every `Ctrl+F1`. One-dir mode unpacks once at
  install time.
- **Native packages (deb, AppImage, MSI)**: better UX per platform but much
  more maintenance. Revisit if the curl installer proves insufficient.
- **Docker**: wrong fit for a desktop plugin calling a local binary.
