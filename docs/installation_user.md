# Installation

This project consists of both the inference and training code. Most users will only be interested in the inference part, so that the below only comprises of the inference part that you need to execute the plugin from within Xournal++.

The training part is optional and allows to help to train our own models which improve over time. This installation process is optional and detailed in [the developer installation guide](installation_developer.md).

## Linux

Run `bash INSTALL_LINUX.sh` from repository root directory.

This script also installs the plugin with `uv run xournalpp_htr setup`, which can be run again at any time, e.g. to update the plugin.

## Cross-platform

If you want to install the plugin manually, then execute the following commands:

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Install all dependencies with `uv sync`.
3. Install pre-commit hooks with: `uv run pre-commit install`.
4. Install the plugin with `uv run xournalpp_htr setup`. It finds the plugin directory of your Xournal++ (native or Flatpak) and writes the plugin's `config.lua`. If it picks the wrong place, pass `--plugin-dir`, see the [file locations](https://xournalpp.github.io/guide/file-locations/) in the Xournal++ manual. Snap Xournal++ is not supported in this developer installation.
5. Ensure Xournal++ is on your `PATH`. See [here](https://xournalpp.github.io/guide/file-locations/) for the binary location.

## After installation

Confirm that the installation worked by running `make tests-installation` from repository root directory, and check the plugin setup with `uv run xournalpp_htr doctor`.