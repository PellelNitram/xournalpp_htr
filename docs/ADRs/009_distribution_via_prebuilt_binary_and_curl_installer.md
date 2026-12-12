# ADR 009 – Distribute via Prebuilt Binary and `curl | bash` Installer

- Date: 2026-11-23
- Status: Accepted (2026-12-07, after the proofs of concept 1a to 1c)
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
- Three later proofs of concept tested the assumptions that could change this
  design: [1a](../PoCs/render_pdf_via_app_export_in_plugin.md) (the plugin
  renders the PDF), [1b](../PoCs/pyinstaller_one_dir_binary_of_the_default_pipeline.md)
  (the binary) and [1c](../PoCs/flatpak_and_snap_xournalpp_calling_the_binary.md)
  (Flatpak and snap). All three succeeded; their consequences are part of this
  ADR.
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
8. **The plugin renders the PDF** with `app.export` and passes it to the binary;
   the binary only adds the text layer (see
   [Xournal++ dependency](#xournal-dependency)).
9. **Native, Flatpak and snap Xournal++ are supported**; `setup` handles the
   restrictions of the sandboxed ones (see
   [Flatpak and snap](#flatpak-and-snap)).

## Final setup

### Command-line interface

The binary (and, in developer mode, the installed package) exposes a single
command with subcommands:

| Subcommand | Does | Replaces |
|---|---|---|
| `xournalpp_htr run -if <xopp> -of <pdf> [-p <pipeline>] [--input-pdf <pdf>]` | Produce the searchable PDF; what the plugin calls, with `--input-pdf` | `run_htr.py` |
| `xournalpp_htr setup` | Find the Xournal++ plugin directory (native, Flatpak, snap; `--plugin-dir` to override), copy the plugin there and write `config.lua` pointing at the binary. Does what [Flatpak and snap](#flatpak-and-snap) require. Re-runnable, e.g. after switching Xournal++ packaging. `setup --remove` deletes the plugin folder again (used by `--uninstall`) | `xournalpp-htr-configure` |
| `xournalpp_htr download [-p <pipeline>]` | Fetch the models of a pipeline (default: the default pipeline) into the model cache that each detected Xournal++ reads. For Flatpak, before offline use, or after choosing another pipeline | — |
| `xournalpp_htr benchmark [-p <pipeline>] [-f human\|json] [-d <dataset revision>] [-o <html report>]` | Score a pipeline on the `xournalpp_htr_benchmark` dataset (recall × (1 − CER) and more); `json` prints only the scores on stdout. Runs through the binary like the other subcommands | `scripts/run_benchmark.py` |
| `xournalpp_htr doctor` | Health check: binary version and commit SHA, plugin dir and files, `config.lua` paths, Xournal++ found and version (≥ 1.2 for `app.export`), HF Hub reachable, model cache, the end of the plugin's `run.log` if the last run failed (the plugin passes `run --log-file`, as Xournal++ has no console, and shows a dialog when the command fails) and, for Flatpak and snap, the points in [Flatpak and snap](#flatpak-and-snap). Prints what is wrong and how to fix it; first thing to ask for in a bug report | — |

`setup`, `download` and `doctor` share the detection code. New subcommands can be added
later without new entry points.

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
install.sh                     # Linux
install.ps1                    # Windows
```

`config.lua` is not shipped; `setup` writes it.

PyInstaller bundles code, interpreter and libraries in one of two forms.
*One-dir* (`--onedir`, default) produces a folder with the executable and an
`_internal/` subfolder of libraries; it starts fast because everything is
already on disk. *One-file* (`--onefile`) packs everything into a single
executable that extracts itself to a temporary folder on every launch, which
is slower and more often flagged by Windows antivirus. Since the release is a
zip installed by a script anyway, the folder costs nothing, so we use one-dir.

[PoC 1b](../PoCs/pyinstaller_one_dir_binary_of_the_default_pipeline.md) built
and ran such a bundle in clean Ubuntu 22.04 and 20.04 containers: no `torch`,
542 MB unpacked, 301 MB as zip, about 3 to 4 s startup. The build needs:

- an Ubuntu 20.04 build container (the bundle then needs glibc ≥ 2.28),
- `excludes=['tkinter']` in the spec; otherwise the run crashes whenever a
  display is set, which is always the case when the plugin starts the binary,
- `opencv-python-headless` instead of `opencv-python`,
- the spec file in the repository (`*.spec` is in `.gitignore`, so it needs an
  exception).

Before the first release only these cheap size reductions were required, plus
either dropping `hf_xet` or bundling its metadata. WP 10 then removed `scipy`,
`scikit-learn` and `pandas` from inference: the word detector's DBSCAN is now a
short function in `postprocessing.py`, tested against scikit-learn's labels, and
the two libraries moved to the training extras and the test group. This took the
Linux bundle from 478 MB to 358 MB unpacked and from 191 MB to 145 MB as zip,
with identical predictions. The `pymupdf` layout module the PoC feared is not in
the bundle at all (the 51 MB of `pymupdf` is its PDF engine, which is needed), so
there was nothing to exclude.

### What `install.sh` does

`install.sh` is kept thin: it only fetches the binary, and all configuration
lives in `xournalpp_htr setup` (same split as
[fizzy-cli](https://github.com/basecamp/fizzy-cli)):

1. Detect OS and architecture; pick the matching zip.
2. Download zip and checksum from the release, verify SHA256.
3. Unpack to `~/.local/share/xournalpp-htr/<version>/`, symlink `current`.
   `setup` writes the path through `current` into `config.lua`, so it stays
   valid across updates; once `setup` succeeded, older versions are removed.
4. Run `xournalpp_htr setup` (finds the plugin directory, copies the plugin,
   writes `config.lua`; see [Command-line interface](#command-line-interface)
   and [Flatpak and snap](#flatpak-and-snap)).
5. Link `~/.local/bin/xournalpp_htr` to the binary, so that users can type
   `xournalpp_htr`. A file or link of that name that the installer did not make
   is left alone.
6. Print a success message and the shortcut (`Ctrl+F1`).

Configuration logic is Python, so it is unit-testable, shared with `doctor`,
and identical on Windows, where `install.ps1` is an equally thin download
script. `--uninstall` stays in the install script, since a running Windows
executable cannot delete itself.

The script is `packaging/install.sh`. Each release ships its own copy, and CI
writes that release's version into it when publishing. A script therefore
always installs the release it was downloaded from, and the URL alone picks the
version:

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

### Flatpak and snap

Both sandboxed packagings work
([PoC 1c](../PoCs/flatpak_and_snap_xournalpp_calling_the_binary.md), Xournal++
1.3.8), each with one restriction that `setup` takes care of.

| | Flatpak | Snap |
|---|---|---|
| Plugin directory | `~/.var/app/com.github.xournalpp.xournalpp/config/xournalpp/plugins/` | `~/snap/xournalpp/current/.config/xournalpp/plugins/` |
| Restriction | No network, so the plugin's run cannot download models | Cannot execute from hidden folders such as `~/.local/share/` |
| `setup` | Calls `download`, which puts the models into the Flatpak cache (`~/.var/app/com.github.xournalpp.xournalpp/cache/huggingface`), and says so | Also places a copy of the binary in `~/snap/xournalpp/common/xournalpp-htr/` and points `config.lua` at it |

- Only snap users get the second copy; the install location stays the same for
  everyone else. Updating (which re-runs `setup`) refreshes the copy and
  `setup --remove` deletes it.
- **Snap is not supported in developer mode**: there `config.lua` points at a
  script inside a virtualenv, which cannot simply be copied into the snap
  folder. `setup` and `doctor` say so.
- We do not change Flatpak permissions. A Flatpak user who selects another
  pipeline runs `xournalpp_htr download -p <pipeline>`, and `doctor` says so
  when models are missing. Granting the network
  (`flatpak override --user --share=network ...`) is the user's own choice;
  `flatpak-spawn --host` is not used, as it needs permission to run any command
  on the host.
- Inside a snap `$HOME` is not the user's home directory. The plugin therefore
  builds no paths from `$HOME`: `config.lua` holds absolute paths written by
  `setup`, and the temporary PDF goes to `os.tmpname()`.

### CI/CD flow

Every trigger runs the same build job per OS: `pyinstaller xournalpp_htr.spec`
(on Linux in an Ubuntu 20.04 container, see [Release contents](#release-contents)),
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
  version (`dev` for pull requests and local builds) and commit SHA into
  `xournalpp_htr/_version.py` of its working copy. `xournalpp_htr --version` and `doctor` print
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

On Linux, `build-binary` and `check-plugin-syntax` run in an Ubuntu 20.04
container (`packaging/linux_build.Dockerfile`), so they need Docker, as does the
smoke test's clean container.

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
| Install test: `install.sh` or `install.ps1` (run as in the docs, from a local web server) on the clean runner, check plugin files, `config.lua` and binary path, run `xournalpp_htr doctor`, then `--uninstall` | Broken installer or `setup`, wrong paths | Every build |
| `luac -p` on the plugin | Lua syntax errors | Every build |
| Quality gate: see below (not built yet) | Silent accuracy regressions | Release workflow (and `nightly`) |

**Quality gate (decided against for now).** WP 9 built only the `benchmark`
subcommand. A blocking gate was judged not worth it yet: the benchmark needs the
network (a blip would block a fine release), adds minutes to every build, and
deliberate accuracy trade-offs would need an override process; accidental
regressions are rare, as the accuracy changes with models and pipelines that the
maintainer changes on purpose. The design below stays as the plan if a regression
ever slips through; `xournalpp_htr benchmark -f json` is its building block, and
until then the maintainer can run it by hand before a release. The first release
with `benchmark` is the first that could serve as a baseline.

The benchmark dataset `xournalpp_htr_benchmark` will grow,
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
powershell -ExecutionPolicy ByPass -c "iex ((New-Object Net.WebClient).DownloadString('https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.ps1'))"
```

`WebClient.DownloadString` downloads the script as text and `iex` runs it. (The
shorter `irm ... | iex` of uv does not work: GitHub serves release files as
`application/octet-stream`, which `irm` returns as bytes.) A piped script cannot
take options, so those go through a script block; this is also the uninstall
syntax:

```powershell
powershell -ExecutionPolicy ByPass -c "& ([scriptblock]::Create((New-Object Net.WebClient).DownloadString('https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.ps1'))) -Uninstall"
```

`install.ps1` does what `install.sh` does, with these differences:

- It unpacks to `%LOCALAPPDATA%\xournalpp-htr\<version>\`, and `current` is a
  junction (a symlink needs more rights).
- Instead of a link in `~/.local/bin`, it adds `...\current\xournalpp_htr` to
  the `PATH` of the user (not of the machine); `-NoModifyPath` or the
  environment variable `XOURNALPP_HTR_NO_MODIFY_PATH` skips that, and
  uninstalling removes the entry again.
- Options are `-PluginDir`, `-FromZip` and `-Uninstall`.
- Checksum and unpacking use .NET classes, as the PowerShell modules differ
  between versions.

Prerequisite: Xournal++ ≥ 1.2 is installed (native, Flatpak or snap); tested
with 1.3.7 and 1.3.8.

## Xournal++ dependency

Producing the searchable PDF needs a render of the `.xopp` as PDF. Today the
Python code calls `xournalpp <file> -p <out.pdf>` from `$PATH`
(`utils.export_to_pdf_with_xournalpp`). That breaks for the binary on Windows
(Xournal++ is rarely on `PATH`), for Flatpak/snap installs (the command is
`flatpak run com.github.xournalpp.xournalpp`) and in CI (no Xournal++, no
display).

**The plugin renders the PDF, the binary only adds the text layer.**
The plugin runs inside Xournal++, which can export the open document itself
via the Lua API (`app.export`, Xournal++ ≥ 1.2). The plugin exports to a
temporary PDF and calls

```
xournalpp_htr run -if notes.xopp --input-pdf /tmp/xyz.pdf -of notes_searchable.pdf
```

- [PoC 1a](../PoCs/render_pdf_via_app_export_in_plugin.md): `app.export` gives
  the same PDF as `xournalpp -p` (page count and size, pixels, PDF backgrounds,
  text layer), including unsaved changes. It has to be called from the menu
  callback, not while the plugin initialises.
- No Xournal++ path to find or configure on any OS or packaging.
- The smoke test runs on a `.xopp` + PDF fixture pair from
  `xournalpp_htr_examples`, so CI needs no Xournal++.
- Needs a new `--input-pdf` option; without it the CLI keeps calling
  `xournalpp` as today (developer mode, scripts). From inside the binary that
  call must restore `LD_LIBRARY_PATH` from `LD_LIBRARY_PATH_ORIG`, or the
  system `xournalpp` loads the bundled libraries and fails.
- **Demo**: the HF Space demo (`scripts/demo.py`) does not use the CLI or the
  plugin. It calls `utils.export_to_pdf_with_xournalpp` directly, with
  Xournal++ installed in its Docker image. That function stays, so the demo is
  unaffected by `--input-pdf`. Confirm by building and running the demo image
  after the change.

## Work packages

| # | Work package | Notes |
|---|---|---|
| 0 | Make the best pipeline the default, drop `htr_pipeline` | First: PoC 1b needs the new pipeline |
| 0b | Remove pipelines that cannot run in the binary (need `torch`/`transformers` or a local export, e.g. TrOCR, OnlineHTR) and their extras | Never made ONNX/numpy-ready because their accuracy was subpar |
| 1a | PoC: plugin renders the PDF via `app.export`, same result as `xournalpp -p` | Done: [`app.export` works](../PoCs/render_pdf_via_app_export_in_plugin.md) |
| 1b | PoC: PyInstaller one-dir binary of the new default pipeline on a clean Docker image; size, startup time; verify that the default pipeline runs without `torch` and that `torch` is not pulled into the binary | Done: [runs without `torch`](../PoCs/pyinstaller_one_dir_binary_of_the_default_pipeline.md) |
| 1c | PoC: Flatpak/snap Xournal++ calling a binary outside its sandbox | Done: [both work](../PoCs/flatpak_and_snap_xournalpp_calling_the_binary.md) |
| 2 | Write PoC results into this ADR and mark it Accepted | Gate for 3 onwards |
| 2b | Single entry point `xournalpp_htr` with subcommands `run` (from `run_htr.py`), `setup` incl. `--remove` (from `configure.py`), `download` and `doctor` | Before 3, so the CLI changes land in the new structure. Includes the [Flatpak and snap](#flatpak-and-snap) handling |
| 3 | `--input-pdf` option and plugin uses `app.export`; slim user dependency set (`opencv-python-headless`, `hf_xet`); restore `LD_LIBRARY_PATH` for a child `xournalpp`; confirm the demo still works | Also pass `_M.pipeline` from `config.lua` as `-p` (today `main.lua` ignores it, so users cannot select a pipeline) |
| 4 | CI workflow (Linux): build, smoke test, `luac -p`, run artifact; logic in `make` targets runnable locally; fixture PDF added to `xournalpp_htr_examples` | Track the spec file; build as in [Release contents](#release-contents) |
| 5 | `install.sh`: download, checksum, unpack, call `xournalpp_htr setup`, `--uninstall`, `--plugin-dir`, `--from-zip`; install test in CI | Needs `unzip`; check for it and keep the executable bits |
| 6 | Release jobs: monthly cron + manual button (CalVer), `nightly` pre-release, checksums, version + SHA embedded in the binary (`--version`) | Quality gate follows in WP 9 |
| 7 | Docs: install, update, uninstall commands in `installation_user.md` | Last for Linux |
| 8 | Windows build + `install.ps1` | After Linux is stable |
| 9 | `xournalpp_htr benchmark` subcommand (from `scripts/run_benchmark.py`); the quality gate built on it was deferred | Done (subcommand) |
| 10 | Slim the binary further: no `scipy`, `scikit-learn` or `pandas` | Done |

The PoCs (1a–1c) came before the CI and installer work because each could
change the design; each took hours, not days. The CalVer and `nightly`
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

- Binary size (145 MB zip, 358 MB unpacked on Linux; snap users have it twice
  unless hard links are used) and per-OS build maintenance.
- The first run of each pipeline needs internet access to download its models;
  Flatpak users fetch them with `xournalpp_htr download`.
- `curl | bash` requires trust; mitigated by version pinning, checksums and a
  short readable script.

## Open questions

1. ~~**Models**: bundle or download?~~ **Decided: download on first use**
   (see [Decision](#decision) item 1). Pipelines already fetch their models
   from the HF Hub and cache them (`inference_models.py`); this keeps the zip
   small and lets users pick any pipeline in the binary. Pipelines that cannot
   run in the binary are removed (WP 0b).
2. ~~**Dependencies**: does the default pipeline run without `torch`?~~
   **Yes** ([PoC 1b](../PoCs/pyinstaller_one_dir_binary_of_the_default_pipeline.md));
   size is covered in [Release contents](#release-contents).
3. ~~**Flatpak/snap Xournal++**: can the plugin execute a binary outside the
   sandbox?~~ **Yes, both**
   ([PoC 1c](../PoCs/flatpak_and_snap_xournalpp_calling_the_binary.md)), see
   [Flatpak and snap](#flatpak-and-snap).
4. ~~**Xournal++ dependency**: does `app.export` replace the `xournalpp -p`
   call?~~ **Yes** ([PoC 1a](../PoCs/render_pdf_via_app_export_in_plugin.md)),
   see [Xournal++ dependency](#xournal-dependency).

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
- **A configured Xournal++ path** (`--xournalpp <command>`, written to
  `config.lua`) so the binary renders the PDF: the fallback had `app.export`
  fallen short. Not needed after PoC 1a.
- **`tar.gz` for Linux**: smaller (235 MB against 301 MB), but zip keeps one
  archive format for all OSes.
- **A non-hidden install folder for everyone** (for snap): one code path, but a
  visible folder in every home directory.
