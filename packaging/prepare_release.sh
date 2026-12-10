#!/usr/bin/env bash
# Put the assets of a release into a folder: the zips, their checksums and the
# `install.sh` that installs this version.
#
#   prepare_release.sh <version> <folder with the zips> <new folder>
set -euo pipefail

version=$1 zips=$2 assets=$3

mkdir -p "$assets"
cp "$zips"/xournalpp-htr-*.zip "$assets/"
(cd "$assets" && sha256sum xournalpp-htr-*.zip >SHA256SUMS)
sed "0,/__VERSION__/s//$version/" "$(dirname "$0")/install.sh" >"$assets/install.sh"
