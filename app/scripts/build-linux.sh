#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$APP_DIR"

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64) TRIPLE="x86_64-unknown-linux-gnu" ;;
  aarch64|arm64) TRIPLE="aarch64-unknown-linux-gnu" ;;
  *) echo "Unsupported Linux arch: $ARCH" >&2; exit 1 ;;
esac

if [[ ! -x "src-tauri/binaries/ffmpeg-$TRIPLE" || ! -x "src-tauri/binaries/ffprobe-$TRIPLE" || ! -x "src-tauri/binaries/deep-filter-$TRIPLE" ]]; then
  echo "Mengunduh sidecar statis Linux ($TRIPLE)..."
  "$SCRIPT_DIR/fetch-ffmpeg.sh" "$TRIPLE"
fi

if [[ ! -d "node_modules" ]]; then
  npm install
fi

echo "Build Tauri bundle (.AppImage / .deb)..."
npx tauri build

echo "Build CLI release (roughcut)..."
cargo build --release -p roughcut-cli

echo "Selesai:"
ls -lh target/release/roughcut
find target/release/bundle -maxdepth 3 \( -name "*.AppImage" -o -name "*.deb" \) -exec du -sh {} + || true
