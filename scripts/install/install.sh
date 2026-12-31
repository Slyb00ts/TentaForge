#!/bin/sh
# =============================================================================
# File:        install.sh
# Description: Installs the TentaForge engine (`tenta`) from GitHub Releases on
#              Linux and macOS, for the user who runs it: no root, no system
#              setting, nothing outside the prefix and one link on PATH.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/Slyb00ts/TentaForge/main/scripts/install/install.sh | sh
#   curl -fsSL .../install.sh | sh -s -- --version v0.4.0
#
# Options:
#   --version <tag>    install that release (default: the newest)
#   --prefix <dir>     install root (default: ~/.local/share/tentaforge)
#   --bin-dir <dir>    where the `tenta` link goes (default: ~/.local/bin)
#   --archive <file>   install a local archive (offline; <file>.sha256 beside it)
#   --help
#
# Layout:
#   <prefix>/versions/<version>/tenta   the engine, one directory a version
#   <prefix>/current                    link to the live version (swapped atomically)
#   <bin-dir>/tenta                     link on PATH
# Models are downloaded by the engine into its own cache (`tenta models pull`).
# =============================================================================
set -eu

REPO="Slyb00ts/TentaForge"
VERSION="latest"
PREFIX="${HOME:?HOME is not set}/.local/share/tentaforge"
BIN_DIR="$HOME/.local/bin"
ARCHIVE_FILE=""

if [ -t 1 ]; then
  C_BOLD="$(printf '\033[1m')"; C_RED="$(printf '\033[0;31m')"
  C_GREEN="$(printf '\033[0;32m')"; C_YELLOW="$(printf '\033[0;33m')"
  C_BLUE="$(printf '\033[0;34m')"; C_RESET="$(printf '\033[0m')"
else
  C_BOLD=""; C_RED=""; C_GREEN=""; C_YELLOW=""; C_BLUE=""; C_RESET=""
fi
log()  { printf "%s==>%s %s\n" "$C_BLUE" "$C_RESET" "$*"; }
ok()   { printf "%s  ok%s %s\n" "$C_GREEN" "$C_RESET" "$*"; }
warn() { printf "%s  !!%s %s\n" "$C_YELLOW" "$C_RESET" "$*" >&2; }
die()  { printf "%s  xx%s %s\n" "$C_RED" "$C_RESET" "$*" >&2; exit 1; }

# Written out, not read from this file: under `curl | sh` there is no file to read.
usage() {
  cat <<'USAGE'
Installs the TentaForge engine (tenta) for the user who runs it.

  --version <tag>    install that release (default: the newest)
  --prefix <dir>     install root (default: ~/.local/share/tentaforge)
  --bin-dir <dir>    where the tenta link goes (default: ~/.local/bin)
  --archive <file>   install a local archive (offline; <file>.sha256 beside it)
  --help
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --version)  [ $# -ge 2 ] || die "--version needs a tag"; VERSION="$2"; shift 2 ;;
    --prefix)   [ $# -ge 2 ] || die "--prefix needs a directory"; PREFIX="$2"; shift 2 ;;
    --bin-dir)  [ $# -ge 2 ] || die "--bin-dir needs a directory"; BIN_DIR="$2"; shift 2 ;;
    --archive)  [ $# -ge 2 ] || die "--archive needs a file"; ARCHIVE_FILE="$2"; shift 2 ;;
    --help|-h)  usage; exit 0 ;;
    *)          die "unknown option: $1 (see --help)" ;;
  esac
done

# =============================================================================
# Platform
# =============================================================================
detect_target() {
  os=$(uname -s); arch=$(uname -m)
  case "$os/$arch" in
    Linux/x86_64)          TARGET="x86_64-unknown-linux-gnu" ;;
    Linux/aarch64)         TARGET="aarch64-unknown-linux-gnu" ;;
    Darwin/arm64)          TARGET="aarch64-apple-darwin" ;;
    Darwin/x86_64)         die "Intel Macs are not supported: the Apple backend needs Apple silicon." ;;
    *)                     die "No release for $os on $arch. Windows: use install.ps1." ;;
  esac
  ok "Platform: $TARGET"
}

version_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }

# The release is linked on Ubuntu 22.04, so its C library is the floor.
check_libc_floor() {
  [ "$(uname -s)" = "Linux" ] || return 0
  if ldd --version 2>&1 | grep -qi musl; then
    die "This system uses musl; the release needs glibc 2.35 or newer."
  fi
  have=$(ldd --version 2>/dev/null | head -1 | sed 's/.* //')
  [ -n "$have" ] || { warn "Could not read the glibc version; continuing."; return 0; }
  version_ge "$have" "2.35" || die "glibc $have is older than 2.35, which the release needs."
}

need() { command -v "$1" >/dev/null 2>&1 || die "$1 is needed and was not found."; }

# =============================================================================
# Download
# =============================================================================
resolve_version() {
  [ "$VERSION" = "latest" ] || return 0
  log "Resolving the newest version"
  VERSION=$(curl -fsSL "https://api.github.com/repos/$REPO/releases?per_page=10" \
    | grep -m1 '"tag_name"' | sed 's/.*"\(v[^"]*\)".*/\1/')
  [ -n "$VERSION" ] || die "Could not resolve a version from the GitHub API."
  ok "Version: $VERSION"
}

verify_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    ( cd "$TMP" && sha256sum -c tentaforge.tar.gz.sha256 >/dev/null ) || die "Checksum mismatch."
  elif command -v shasum >/dev/null 2>&1; then
    ( cd "$TMP" && shasum -a 256 -c tentaforge.tar.gz.sha256 >/dev/null ) || die "Checksum mismatch."
  else
    die "Neither sha256sum nor shasum: the archive cannot be verified."
  fi
  ok "Checksum OK"
}

download_archive() {
  TMP=$(mktemp -d)
  trap 'rm -rf "$TMP"' EXIT
  ARCHIVE="$TMP/tentaforge.tar.gz"
  if [ -n "$ARCHIVE_FILE" ]; then
    log "Using a local archive: $ARCHIVE_FILE"
    [ -f "$ARCHIVE_FILE.sha256" ] || die "No $ARCHIVE_FILE.sha256 beside the archive."
    cp "$ARCHIVE_FILE" "$ARCHIVE"
    cp "$ARCHIVE_FILE.sha256" "$ARCHIVE.sha256"
  else
    resolve_version
    name="tentaforge-${VERSION}-${TARGET}.tar.gz"
    url="https://github.com/$REPO/releases/download/$VERSION/$name"
    log "Downloading $name"
    curl -fL --progress-bar "$url" -o "$ARCHIVE" || die "Download failed: $url"
    curl -fsSL "$url.sha256" -o "$ARCHIVE.sha256" || die "No checksum for $name."
  fi
  # The checksum file names the archive it was made from; keep the digest, name ours.
  digest=$(awk '{print $1; exit}' "$ARCHIVE.sha256")
  printf '%s  %s\n' "$digest" "tentaforge.tar.gz" > "$ARCHIVE.sha256"
  verify_sha256
}

# =============================================================================
# Install
# =============================================================================
install_files() {
  log "Unpacking"
  tar -xzf "$ARCHIVE" -C "$TMP"
  inner=$(find "$TMP" -maxdepth 1 -type d -name 'tentaforge-*' | head -1)
  [ -n "$inner" ] && [ -x "$inner/tenta" ] || die "The archive has an unexpected structure."
  # The version comes from the binary, so a local archive lands under its true name.
  ver=$("$inner/tenta" --version 2>/dev/null | awk '{print $2}')
  [ -n "$ver" ] || die "The binary does not report a version (does it run on this machine?)."
  mkdir -p "$PREFIX/versions" "$BIN_DIR"
  target_dir="$PREFIX/versions/$ver"
  staged="$PREFIX/versions/.$ver.new"
  rm -rf "$staged"
  cp -R "$inner" "$staged"
  if [ -d "$target_dir" ]; then
    rm -rf "$PREFIX/versions/.$ver.old"
    mv "$target_dir" "$PREFIX/versions/.$ver.old"
  fi
  mv "$staged" "$target_dir"
  rm -rf "$PREFIX/versions/.$ver.old"
  # Rename over the link, never unlink-then-link: a reader never sees `current` missing. The
  # link itself is replaced (`-T` in GNU and BusyBox, `-h` in BSD and macOS): a plain `mv` would
  # follow the old link and move the new one into the old version's directory.
  rm -f "$PREFIX/current.new"
  ln -s "$target_dir" "$PREFIX/current.new"
  mv -Tf "$PREFIX/current.new" "$PREFIX/current" 2>/dev/null \
    || mv -hf "$PREFIX/current.new" "$PREFIX/current" 2>/dev/null \
    || { rm -f "$PREFIX/current"; mv "$PREFIX/current.new" "$PREFIX/current"; }
  [ "$(readlink "$PREFIX/current")" = "$target_dir" ] \
    || die "Could not switch $PREFIX/current to $ver."
  ln -sfn "$PREFIX/current/tenta" "$BIN_DIR/tenta"
  printf '%s\n' "{\"version\":\"$ver\",\"target\":\"$TARGET\",\"prefix\":\"$PREFIX\",\"bin_dir\":\"$BIN_DIR\"}" \
    > "$PREFIX/install-receipt.json"
  INSTALLED="$ver"
  ok "Installed $ver in $target_dir"
}

report() {
  case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) warn "$BIN_DIR is not on PATH. Add it to your shell profile:  export PATH=\"$BIN_DIR:\$PATH\"" ;;
  esac
  printf '\n%sTentaForge %s is installed.%s\n\n' "$C_BOLD" "$INSTALLED" "$C_RESET"
  printf '  tenta models list                       what can be downloaded\n'
  printf '  tenta models pull <id>                  download a model\n'
  printf '  tenta --model <id or file> serve        serve it on http://127.0.0.1:8080\n'
  printf '  tenta --help                            how to start a model\n\n'
  printf 'Uninstall: curl -fsSL https://raw.githubusercontent.com/%s/main/scripts/install/uninstall.sh | sh\n' "$REPO"
}

need uname; need tar; need awk; need sed
[ -n "$ARCHIVE_FILE" ] || need curl
detect_target
check_libc_floor
download_archive
install_files
report
