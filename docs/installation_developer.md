# Development installation

This is the installation from source, with the inference and training code. To
only use the plugin on Linux, [install a release](installation_user.md) instead.

## Linux

Clone the repository and run `bash INSTALL_LINUX.sh` from its root directory.
The script also installs the plugin with `uv run xournalpp_htr setup`, which can
be run again at any time, e.g. to update the plugin.

## Cross-platform

To install manually, execute the following in the cloned repository:

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Install all dependencies with `uv sync`.
3. Install pre-commit hooks with: `uv run pre-commit install`.
4. Install the plugin with `uv run xournalpp_htr setup`. It finds the plugin directory of your Xournal++ (native or Flatpak) and writes the plugin's `config.lua`. If it picks the wrong place, pass `--plugin-dir`, see the [file locations](https://xournalpp.github.io/guide/file-locations/) in the Xournal++ manual. Snap Xournal++ is not supported in this developer installation.
5. Ensure Xournal++ is on your `PATH`. See [here](https://xournalpp.github.io/guide/file-locations/) for the binary location.

## After installation

Confirm that the installation worked by running `make tests-installation` from
the repository root directory, and check the plugin setup with
`uv run xournalpp_htr doctor`. Jupyter comes with `uv sync --extra dev`.

## Building the release binary

On Linux, with Docker installed:

```bash
make build-binary        # dist/xournalpp-htr-linux-<arch>.zip
make smoke-test-binary   # runs it in a container without Python and Xournal++
make install-test        # installs, updates and uninstalls it in a temporary home
make tests-plugin        # runs plugin/main.lua with a real Lua and a stub of Xournal++
```

On Windows the same targets build and test the Windows zip directly, without
Docker: you need [uv](https://docs.astral.sh/uv/) and `make`. The smoke test
cannot use a clean container there and runs on the machine itself.

`make install-local` installs the built zip for your own user, as a release
would; the plugin then calls the binary instead of your checkout until you run
`uv run xournalpp_htr setup` again. Undo it with
`bash packaging/install.sh --uninstall`, which also removes the plugin.

CI runs the same targets (except `install-local`) on Linux and Windows, and `make check-plugin-syntax` on Linux, on every pull request;
the zip is attached to the workflow run
([ADR 009](ADRs/009_distribution_via_prebuilt_binary_and_curl_installer.md)).

## Releases

| What | When | How |
|---|---|---|
| `nightly` pre-release | Every push to `master` that passes the checks | Automatic |
| Release `YYYY.MM.PATCH` | 1st of the month, if there are new commits | Automatic |
| Hotfix release | On demand | GitHub → *Actions* → *Release* → *Run workflow* on `master` |

`scripts/next_calver.sh` prints the version the next release would get (run
`git fetch --tags` first). To roll back, install an older release with its own
`install.sh`. GitHub pauses scheduled workflows of a repository without activity
for 60 days; re-enable the workflow on the *Actions* page then.

