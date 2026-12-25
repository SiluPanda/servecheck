#!/bin/sh
# Install servecheck from GitHub Releases with SHA-256 verification.
# Downloads directly via GitHub Releases redirects (no api.github.com 60 req/hr rate limit).
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/SiluPanda/servecheck/main/scripts/install.sh | sh
#   VERSION=v0.2.0 INSTALL_DIR=/usr/local/bin sh scripts/install.sh
set -eu

REPO="SiluPanda/servecheck"
BIN="servecheck"
VERSION="${VERSION:-latest}"

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: required command '$1' not found" >&2
    exit 1
  fi
}

in_path() {
  case ":${PATH:-}:" in
    *":$1:"*) return 0 ;;
    *) return 1 ;;
  esac
}

choose_install_dir() {
  if [ -n "${INSTALL_DIR:-}" ]; then
    printf '%s\n' "$INSTALL_DIR"
    return
  fi
  for dir in /opt/homebrew/bin /usr/local/bin; do
    if in_path "$dir" && [ -d "$dir" ] && [ -w "$dir" ]; then
      printf '%s\n' "$dir"
      return
    fi
  done
  printf '%s\n' "$HOME/.local/bin"
}

need_cmd curl
need_cmd tar
need_cmd awk

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
case "$OS" in
  darwin|linux) ;;
  *)
    echo "error: unsupported OS '$OS' (supported: darwin, linux)" >&2
    exit 1
    ;;
esac

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) ARCH="amd64" ;;
  arm64|aarch64) ARCH="arm64" ;;
  *)
    echo "error: unsupported architecture '$ARCH' (supported: amd64, arm64)" >&2
    exit 1
    ;;
esac

INSTALL_DIR="$(choose_install_dir)"

TMPDIR_WORK="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_WORK"' EXIT

if [ "$VERSION" = "latest" ]; then
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  case "$VERSION" in
    v*) TAG="$VERSION" ;;
    *) TAG="v$VERSION" ;;
  esac
  BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
fi

echo "Fetching release checksums (${VERSION})..."
curl -fsSL "${BASE_URL}/checksums.txt" -o "${TMPDIR_WORK}/checksums.txt"

SUFFIX="_${OS}_${ARCH}.tar.gz"
MATCH_LINE="$(awk -v bin="$BIN" -v suf="$SUFFIX" '
  {
    fname = $2
    sub(/^\*/, "", fname)
    if (index(fname, bin "_") == 1 && substr(fname, length(fname) - length(suf) + 1) == suf) {
      print $1 " " fname
      exit
    }
  }
' "${TMPDIR_WORK}/checksums.txt")"

if [ -z "$MATCH_LINE" ]; then
  echo "error: no release archive matching ${BIN}_*${SUFFIX} in checksums.txt" >&2
  exit 1
fi

EXPECTED="$(printf '%s\n' "$MATCH_LINE" | awk '{print $1}')"
ARCHIVE="$(printf '%s\n' "$MATCH_LINE" | awk '{print $2}')"

echo "Downloading ${ARCHIVE}..."
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMPDIR_WORK}/${ARCHIVE}"

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "${TMPDIR_WORK}/${ARCHIVE}" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL="$(shasum -a 256 "${TMPDIR_WORK}/${ARCHIVE}" | awk '{print $1}')"
else
  echo "error: neither sha256sum nor shasum found; refusing unverified install" >&2
  exit 1
fi

if [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "error: SHA-256 mismatch for ${ARCHIVE}" >&2
  echo "  expected: ${EXPECTED}" >&2
  echo "  actual:   ${ACTUAL}" >&2
  exit 1
fi

mkdir -p "$INSTALL_DIR"
tar -xzf "${TMPDIR_WORK}/${ARCHIVE}" -C "${TMPDIR_WORK}"
install -m 0755 "${TMPDIR_WORK}/${BIN}" "${INSTALL_DIR}/${BIN}"

echo "Installed ${BIN} to ${INSTALL_DIR}/${BIN}"
"${INSTALL_DIR}/${BIN}" version
if in_path "$INSTALL_DIR"; then
  echo "Try it now (zero GPU required): ${BIN} demo"
else
  echo ""
  echo "Note: '${INSTALL_DIR}' is not currently in your PATH."
  case "${SHELL:-}" in
    */zsh)
      echo "Add it now (zsh):"
      echo "  echo 'export PATH=\"${INSTALL_DIR}:\$PATH\"' >> ~/.zshrc && source ~/.zshrc"
      ;;
    */bash)
      echo "Add it now (bash):"
      echo "  echo 'export PATH=\"${INSTALL_DIR}:\$PATH\"' >> ~/.bashrc && source ~/.bashrc"
      ;;
    *)
      echo "Add it now:"
      echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
      ;;
  esac
fi
