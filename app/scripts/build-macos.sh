#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$APP_DIR"

TRIPLE="aarch64-apple-darwin"
if [[ ! -x "src-tauri/binaries/ffmpeg-$TRIPLE" || ! -x "src-tauri/binaries/ffprobe-$TRIPLE" || ! -x "src-tauri/binaries/deep-filter-$TRIPLE" ]]; then
  echo "Static sidecars (ffmpeg/ffprobe/deep-filter) belum lengkap, mengunduh..."
  "$SCRIPT_DIR/fetch-ffmpeg.sh" "$TRIPLE"
fi

echo "Memverifikasi linkage statis sidecar..."
for bin in "src-tauri/binaries/ffmpeg-$TRIPLE" "src-tauri/binaries/ffprobe-$TRIPLE" "src-tauri/binaries/deep-filter-$TRIPLE"; do
  if [[ -x "$bin" ]] && otool -L "$bin" | grep -qE '(/opt/homebrew|/usr/local)'; then
    echo "ERROR: $bin masih bergantung ke Homebrew/usr/local!" >&2
    exit 1
  fi
done

echo "Menjalankan npx tauri build..."
npx tauri build

echo "Build selesai:"
find target/release/bundle -maxdepth 3 \( -name "*.app" -o -name "*.dmg" \) -exec du -sh {} +
