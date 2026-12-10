#!/usr/bin/env bash
# Install, update or uninstall the Xournal++ HTR binary on Linux (ADR 009).
#
#   install.sh [--plugin-dir <path>] [--from-zip <zip>] [--uninstall]
#
# This only fetches the files; `xournalpp_htr setup` does the configuration.
set -euo pipefail

VERSION="__VERSION__" # written by the release job
BASE_URL="${XOURNALPP_HTR_BASE_URL:-https://github.com/PellelNitram/xournalpp_htr/releases/download}"

die() {
  echo "Error: $*" >&2
  exit 1
}

need() {
  command -v "$1" >/dev/null || die "\`$1\` is required; please install it."
}

# The command on the user's PATH is a link into the installation.
COMMAND_LINK="$HOME/.local/bin/xournalpp_htr"

# Whether that link is ours, and not something else of the same name.
is_our_link() {
  [[ -L $COMMAND_LINK && $(readlink "$COMMAND_LINK") == "$1"/* ]]
}

link_command() {
  local root="$1"
  if [[ -e $COMMAND_LINK || -L $COMMAND_LINK ]] && ! is_our_link "$root"; then
    echo "Note: $COMMAND_LINK exists and is not from this installer; left as it is."
    return
  fi
  mkdir -p "$(dirname "$COMMAND_LINK")"
  ln -sfn "$root/current/xournalpp_htr/xournalpp_htr" "$COMMAND_LINK"
  [[ :$PATH: == *":$(dirname "$COMMAND_LINK"):"* ]] ||
    echo "Note: add $(dirname "$COMMAND_LINK") to your PATH to use the \`xournalpp_htr\` command."
}

uninstall() {
  local root="$1" binary="$1/current/xournalpp_htr/xournalpp_htr"
  shift
  if [[ -x $binary ]]; then
    "$binary" setup --remove "$@"
  else
    echo "No installed binary found; a plugin folder may be left in Xournal++."
  fi
  if is_our_link "$root"; then
    rm "$COMMAND_LINK"
  fi
  rm -rf "$root"
  echo "Removed $root."
  echo "Downloaded models are kept; delete them by hand if you like:"
  echo "  ${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub"
}

# Download the release zip to $1/$2 and verify its checksum.
download() {
  local directory="$1" asset="$2"
  [[ $VERSION != __* ]] || die "this copy of install.sh has no version; use --from-zip, or the install.sh of a release."
  need curl
  need sha256sum
  echo "Downloading Xournal++ HTR $VERSION ..."
  curl -fSL --progress-bar -o "$directory/$asset" "$BASE_URL/$VERSION/$asset"
  curl -fsSL -o "$directory/SHA256SUMS" "$BASE_URL/$VERSION/SHA256SUMS"
  (cd "$directory" && grep -E " [ *]?$asset\$" SHA256SUMS | sha256sum --check --quiet) ||
    die "checksum mismatch of $asset; nothing was installed."
}

main() {
  local zip="" remove="" setup_arguments=()
  while (($#)); do
    case "$1" in
    --plugin-dir)
      [[ $# -ge 2 ]] || die "--plugin-dir needs a path."
      setup_arguments=(--plugin-dir "$2")
      shift 2
      ;;
    --from-zip)
      [[ $# -ge 2 ]] || die "--from-zip needs a path."
      zip="$2"
      shift 2
      ;;
    --uninstall)
      remove=yes
      shift
      ;;
    *) die "unknown option $1." ;;
    esac
  done

  local root="$HOME/.local/share/xournalpp-htr"
  if [[ -n $remove ]]; then
    uninstall "$root" "${setup_arguments[@]}"
    return
  fi

  [[ $(uname -s) == Linux ]] || die "this script installs on Linux only."
  [[ $(uname -m) == x86_64 ]] || die "there is no build for $(uname -m) yet."
  need unzip

  local version=local
  [[ $VERSION == __* ]] || version="$VERSION"
  mkdir -p "$root"
  # Not `local`: the trap runs after this function has returned.
  temporary="$(mktemp -d "$root/.new.XXXXXX")"
  trap 'rm -rf "$temporary"' EXIT

  if [[ -z $zip ]]; then
    zip="$temporary/xournalpp-htr-linux-$(uname -m).zip"
    download "$temporary" "$(basename "$zip")"
  fi
  unzip -q "$zip" -d "$temporary/release"
  chmod +x "$temporary/release/xournalpp_htr/xournalpp_htr"

  rm -rf "${root:?}/$version"
  mv "$temporary/release" "$root/$version"
  ln -sfn "$version" "$root/current"

  "$root/current/xournalpp_htr/xournalpp_htr" setup "${setup_arguments[@]}"

  # Remove older versions, now that the plugin no longer needs them.
  find "$root" -mindepth 1 -maxdepth 1 -type d ! -name "$version" ! -name '.new.*' -exec rm -rf {} +

  link_command "$root"

  echo
  echo "Xournal++ HTR is installed. Restart Xournal++ and press Ctrl+F1 on a saved note."
}

# Everything above is only definitions, so a partly downloaded script does nothing.
main "$@"
