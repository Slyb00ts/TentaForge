#!/bin/sh
# =============================================================================
# File:        uninstall.sh
# Description: Removes what install.sh installed: the versions, the `current`
#              link and the link on PATH. Downloaded models are kept unless
#              --models is given.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/Slyb00ts/TentaForge/main/scripts/install/uninstall.sh | sh
#   ... | sh -s -- --models
#
# Options:
#   --prefix <dir>   install root (default: ~/.local/share/tentaforge)
#   --bin-dir <dir>  where the `tenta` link is (default: ~/.local/bin)
#   --models         also remove the engine's model cache
# =============================================================================
set -eu

PREFIX="${HOME:?HOME is not set}/.local/share/tentaforge"
BIN_DIR="$HOME/.local/bin"
MODELS=0

while [ $# -gt 0 ]; do
  case "$1" in
    --prefix)  [ $# -ge 2 ] || { echo "--prefix needs a directory" >&2; exit 1; }; PREFIX="$2"; shift 2 ;;
    --bin-dir) [ $# -ge 2 ] || { echo "--bin-dir needs a directory" >&2; exit 1; }; BIN_DIR="$2"; shift 2 ;;
    --models)  MODELS=1; shift ;;
    *)         echo "unknown option: $1" >&2; exit 1 ;;
  esac
done

# Only a directory this installer made is removed: it holds the receipt.
[ -f "$PREFIX/install-receipt.json" ] || { echo "No TentaForge installation in $PREFIX." >&2; exit 1; }

link="$BIN_DIR/tenta"
if [ -L "$link" ]; then
  case "$(readlink "$link")" in
    "$PREFIX"/*) rm -f "$link" ;;
    *) echo "$link points elsewhere and is left alone." >&2 ;;
  esac
fi
rm -rf "$PREFIX/versions"
rm -f "$PREFIX/current" "$PREFIX/install-receipt.json"
rmdir "$PREFIX" 2>/dev/null || true
echo "TentaForge is removed from $PREFIX."

if [ "$MODELS" = 1 ]; then
  if [ "$(uname -s)" = "Darwin" ]; then
    cache="$HOME/Library/Caches/tentaforge"
  else
    cache="${XDG_CACHE_HOME:-$HOME/.cache}/tentaforge"
  fi
  if [ -d "$cache/models" ]; then
    rm -rf "$cache/models"
    echo "The model cache $cache/models is removed."
  fi
else
  echo "Downloaded models are kept (run again with --models to remove them)."
fi
