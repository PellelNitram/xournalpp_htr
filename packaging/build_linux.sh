#!/bin/bash
# Build the release zip in dist/. Runs inside the container of
# `linux_build.Dockerfile` with the repository mounted read-only at /src.
set -euo pipefail

name="xournalpp-htr-linux-$(uname -m)"

# A copy, so that the build writes nothing into the repository but the result.
mkdir /tmp/source
cd /src
cp -r pyproject.toml uv.lock README.md xournalpp_htr.spec xournalpp_htr plugin /tmp/source/
cd /tmp/source

# What `--version` and `doctor` print, so that bug reports name the exact build.
printf 'VERSION = "%s"\nCOMMIT = "%s"\n' "$RELEASE_VERSION" "$COMMIT" >xournalpp_htr/_version.py

uv sync --frozen --no-dev --group build --no-editable
"$UV_PROJECT_ENVIRONMENT/bin/pyinstaller" --noconfirm --log-level WARN xournalpp_htr.spec

# Release layout (ADR 009): the bundle and the plugin next to each other.
mkdir /tmp/release /tmp/release/plugin
mv dist/xournalpp_htr /tmp/release/
cp plugin/main.lua plugin/plugin.ini /tmp/release/plugin/

# -y keeps symlinks as such; the executable bits are kept by default.
cd /tmp/release
zip -qry "/out/$name.zip.part" xournalpp_htr plugin
mv "/out/$name.zip.part" "/out/$name.zip"
echo "Built dist/$name.zip"
