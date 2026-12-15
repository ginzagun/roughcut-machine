#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN_DIR="$APP_DIR/src-tauri/binaries"
mkdir -p "$BIN_DIR"

detect_triple() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  case "${os}:${arch}" in
    Darwin:arm64|Darwin:aarch64) echo "aarch64-apple-darwin" ;;
    Darwin:x86_64) echo "x86_64-apple-darwin" ;;
    Linux:x86_64) echo "x86_64-unknown-linux-gnu" ;;
    Linux:aarch64|Linux:arm64) echo "aarch64-unknown-linux-gnu" ;;
    *) echo "Unsupported host: ${os}:${arch}" >&2; exit 1 ;;
  esac
}

TRIPLE="${1:-$(detect_triple)}"
FFMPEG_OUT="$BIN_DIR/ffmpeg-$TRIPLE"
FFPROBE_OUT="$BIN_DIR/ffprobe-$TRIPLE"
DEEP_FILTER_OUT="$BIN_DIR/deep-filter-$TRIPLE"
DEEP_FILTER_VERSION="0.5.6"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

verify_macos_static() {
  local bin="$1"
  local deps
  deps="$(otool -L "$bin")"
  if echo "$deps" | grep -qE '(/opt/homebrew|/usr/local)'; then
    echo "ERROR: $bin links dynamically against Homebrew/usr/local:" >&2
    echo "$deps" >&2
    return 1
  fi
  echo "otool -L OK ($bin):"
  echo "$deps" | sed 's/^/  /'
}

if [[ ! -x "$FFMPEG_OUT" || ! -x "$FFPROBE_OUT" ]]; then
  echo "Fetching static ffmpeg/ffprobe for $TRIPLE..."
  if [[ "$TRIPLE" == "aarch64-apple-darwin" ]]; then
    download_ok=false
    # Primary: martin-riedl static macOS arm64 builds
    if curl -fsSL -L "https://ffmpeg.martin-riedl.de/redirect/latest/macos/arm64/release/ffmpeg.zip" -o "$TMP/ffmpeg.zip" &&
       curl -fsSL -L "https://ffmpeg.martin-riedl.de/redirect/latest/macos/arm64/release/ffprobe.zip" -o "$TMP/ffprobe.zip"; then
      unzip -q -o "$TMP/ffmpeg.zip" -d "$TMP/ff"
      unzip -q -o "$TMP/ffprobe.zip" -d "$TMP/fp"
      ff_bin="$(find "$TMP/ff" -type f -name ffmpeg | head -n 1)"
      fp_bin="$(find "$TMP/fp" -type f -name ffprobe | head -n 1)"
      if [[ -n "$ff_bin" && -n "$fp_bin" ]]; then
        cp "$ff_bin" "$FFMPEG_OUT"
        cp "$fp_bin" "$FFPROBE_OUT"
        download_ok=true
      fi
    fi

    # Fallback: evermeet.cx (Universal / Intel or arm64 if available) or ffmpeg-static
    if [[ "$download_ok" != "true" ]]; then
      echo "Primary mirror failed, trying evermeet.cx fallback..."
      curl -fsSL -L "https://evermeet.cx/ffmpeg/getrelease/zip" -o "$TMP/ffmpeg_em.zip"
      curl -fsSL -L "https://evermeet.cx/ffmpeg/getrelease/ffprobe/zip" -o "$TMP/ffprobe_em.zip"
      unzip -q -o "$TMP/ffmpeg_em.zip" -d "$TMP/ff_em"
      unzip -q -o "$TMP/ffprobe_em.zip" -d "$TMP/fp_em"
      ff_bin="$(find "$TMP/ff_em" -type f -name ffmpeg | head -n 1)"
      fp_bin="$(find "$TMP/fp_em" -type f -name ffprobe | head -n 1)"
      cp "$ff_bin" "$FFMPEG_OUT"
      cp "$fp_bin" "$FFPROBE_OUT"
    fi

    chmod +x "$FFMPEG_OUT" "$FFPROBE_OUT"
    verify_macos_static "$FFMPEG_OUT"
    verify_macos_static "$FFPROBE_OUT"

  elif [[ "$TRIPLE" == "x86_64-unknown-linux-gnu" || "$TRIPLE" == "aarch64-unknown-linux-gnu" ]]; then
    if [[ "$TRIPLE" == "x86_64-unknown-linux-gnu" ]]; then
      URL="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz"
      JV_URL="https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz"
    else
      URL="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-gpl.tar.xz"
      JV_URL="https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-arm64-static.tar.xz"
    fi
    if curl -fsSL -L "$URL" -o "$TMP/ffmpeg.tar.xz"; then
      tar -xf "$TMP/ffmpeg.tar.xz" -C "$TMP"
    else
      curl -fsSL -L "$JV_URL" -o "$TMP/ffmpeg.tar.xz"
      tar -xf "$TMP/ffmpeg.tar.xz" -C "$TMP"
    fi
    ff_bin="$(find "$TMP" -type f -name ffmpeg | head -n 1)"
    fp_bin="$(find "$TMP" -type f -name ffprobe | head -n 1)"
    cp "$ff_bin" "$FFMPEG_OUT"
    cp "$fp_bin" "$FFPROBE_OUT"
    chmod +x "$FFMPEG_OUT" "$FFPROBE_OUT"
  else
    echo "No static mirror configured for $TRIPLE" >&2
    exit 1
  fi
fi

if [[ ! -x "$DEEP_FILTER_OUT" ]]; then
  echo "Fetching deep-filter v${DEEP_FILTER_VERSION} for $TRIPLE..."
  DF_BASE="https://github.com/Rikorose/DeepFilterNet/releases/download/v${DEEP_FILTER_VERSION}"
  case "$TRIPLE" in
    aarch64-apple-darwin)
      curl -fsSL -L "$DF_BASE/deep-filter-${DEEP_FILTER_VERSION}-aarch64-apple-darwin" -o "$DEEP_FILTER_OUT"
      chmod +x "$DEEP_FILTER_OUT"
      verify_macos_static "$DEEP_FILTER_OUT"
      ;;
    x86_64-apple-darwin)
      curl -fsSL -L "$DF_BASE/deep-filter-${DEEP_FILTER_VERSION}-x86_64-apple-darwin" -o "$DEEP_FILTER_OUT"
      chmod +x "$DEEP_FILTER_OUT"
      verify_macos_static "$DEEP_FILTER_OUT"
      ;;
    x86_64-unknown-linux-gnu)
      curl -fsSL -L "$DF_BASE/deep-filter-${DEEP_FILTER_VERSION}-x86_64-unknown-linux-musl" -o "$DEEP_FILTER_OUT"
      chmod +x "$DEEP_FILTER_OUT"
      ;;
    aarch64-unknown-linux-gnu)
      echo "NOTICE: No prebuilt deep-filter release asset for aarch64-unknown-linux-gnu." >&2
      echo "Install from source with: cargo install deep-filter-cli && cp \"\$(command -v deep-filter)\" \"$DEEP_FILTER_OUT\"" >&2
      ;;
    *)
      echo "No deep-filter binary configured for $TRIPLE" >&2
      ;;
  esac
fi

"$FFMPEG_OUT" -version | head -n 2
"$FFPROBE_OUT" -version | head -n 2
if [[ -x "$DEEP_FILTER_OUT" ]]; then
  "$DEEP_FILTER_OUT" --version | head -n 1
fi
echo "Sidecars ready at $BIN_DIR"
