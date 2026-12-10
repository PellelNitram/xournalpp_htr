#!/usr/bin/env bash
# Print the version of the next release, `YYYY.MM.PATCH` (ADR 009). Prints
# nothing if there are no commits since the last release. Reads the git tags and
# changes nothing.
set -euo pipefail

tags=$(git tag --list | grep -E '^[0-9]{4}\.[0-9]{2}\.[0-9]+$' || true)
latest=$(sort -V <<<"$tags" | tail -n 1)

if [[ -n $latest && $(git rev-list --count "$latest..HEAD") == 0 ]]; then
  echo "No commits since $latest; nothing to release." >&2
  exit 0
fi

month=${CALVER_MONTH:-$(date -u +%Y.%m)} # CALVER_MONTH is for the tests
patch=$(grep -F "$month." <<<"$tags" | cut -d. -f3 | sort -n | tail -n 1 || true)
echo "$month.$((${patch:--1} + 1))"
