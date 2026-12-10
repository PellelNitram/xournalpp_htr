#!/usr/bin/env bash
# Publish a folder made by `prepare_release.sh` as a GitHub release of the
# checked out commit. CI only; needs GH_TOKEN and GITHUB_REPOSITORY.
#
#   publish_release.sh <version or "nightly"> <folder with the assets>
set -euo pipefail

version=$1 assets=$2
commit=$(git rev-parse HEAD)
install_url="https://github.com/${GITHUB_REPOSITORY:?}/releases/download/$version/install.sh"
notes="Built from commit $commit on $(date -u +%Y-%m-%d).

Install on Linux: \`curl -fsSL $install_url | bash\`"

if [[ $version == nightly ]]; then
  # There is one `nightly`, a pre-release that follows `master`.
  git tag --force nightly "$commit"
  git push --force origin refs/tags/nightly
  if gh release view nightly >/dev/null 2>&1; then
    gh release upload nightly "$assets"/* --clobber
    gh release edit nightly --prerelease --notes "$notes"
  else
    gh release create nightly "$assets"/* --prerelease --title nightly --notes "$notes"
  fi
else
  previous=$(git tag --list | grep -E '^[0-9]{4}\.[0-9]{2}\.[0-9]+$' | sort -V | tail -n 1 || true)
  # This also creates the tag, on the commit that was built.
  gh release create "$version" "$assets"/* --target "$commit" --title "$version" \
    --latest --notes "$notes" --generate-notes ${previous:+--notes-start-tag "$previous"}
fi
