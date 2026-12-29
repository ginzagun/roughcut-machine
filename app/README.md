# Roughcut Machine v2 (Rust + Tauri v2 — Standalone)

Aplikasi desktop & CLI lintas-platform (**macOS Apple Silicon M1+** dan **Linux**) untuk memeras materi rekaman mentah menjadi **1 file roughcut siap pakai/edit** — mendukung **mode Stokshot** (`--engine stockshot`, 1 bagian visual bersih utuh per klip), **mode Potong Jeda Audio** (`--engine silence`), maupun **mode online `gemini-transcribe-1`** (hapus filler & retake, **SRT**, dan **Headless Shotlist**).

Seluruh sidecar (`ffmpeg`, `ffprobe`, dan `deep-filter` DeepFilterNet3) dibundel secara statis di dalam paket aplikasi sehingga pengguna akhir tidak perlu menginstall Python, Homebrew, atau FFmpeg.

## Output yang Dihasilkan
1. **`*_roughcut.mp4`** — Default **H.265 / HEVC (`hvc1`)** via `hevc_videotoolbox` (macOS) / `libx265` (Linux), dengan pilihan **Orientasi × Resolusi × Pad/Crop**.
2. **`*_roughcut.srt`** — Subtitle sinkron dengan hasil potong (mendukung label pembicara saat menggunakan Gemini Transcribe 1).
3. **`*_shotlist.json` & `*_shotlist.md`** — Daftar shot (`S001`, `S002`, ...) lengkap dengan timecode, sumber klip, nomor cue SRT, transkrip, pembicara, dan metrik visual.
4. **Opsional**: timeline DaVinci Resolve (**`*_roughcut.fcpxml`**), laporan penghematan (**`*_report.md`**), serta normalisasi loudness `-14 LUFS` dan **DeepFilterNet** noise suppression.

## Yang Dibuang Otomatis
- **File duplikat**: duplikat persis (ukuran + SHA-256) dan duplikat hasil salin/re-encode (durasi mirip + perceptual dHash 3 frame; versi kualitas terbaik dipertahankan).
- **Klip ketekan**: `< 0,8 detik`.
- **Jeda panjang**: keheningan di atas batas (`0,35` / `0,45` / `0,6` / `1,0 detik`).
- **Filler & Retake** *(dengan `gemini-transcribe-1`)*: `eee`/`emm`/`anu` serta take awal yang diulang (take terakhir dipertahankan).
- **Layar blank / hitam**, **blur**, **b-roll goyang terus-menerus ≥ 3 detik**, dan **ayunan awal/akhir kamera** saat tombol rekam ditekan/dihentikan (filter **Goyang**).
- **Shot *unpurpose***: lensa tertutup jari, terlalu silau (*overexposed*), terlalu gelap, atau bidang polos kosong (langit/lantai/tembok).

---

## Build & Share (macOS M1+)

```bash
cd app
npm ci
./scripts/build-macos.sh
```
Hasilnya berada di `app/target/release/bundle/dmg/`. Untuk membuka di Mac rekan tim (jika belum notarized Apple Developer ID):
```bash
xattr -dr com.apple.quarantine "/Applications/Roughcut Machine v2.app"
```

---

## Build & Pakai di Linux

Prasyarat build di Linux (Ubuntu/Debian):
```bash
sudo apt install -y libwebkit2gtk-4.1-dev build-essential curl wget file libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev patchelf
```
Lalu jalankan:
```bash
cd app
npm ci
./scripts/build-linux.sh
```
Hasilnya:
- Desktop app: `app/target/release/bundle/appimage/*.AppImage` dan `app/target/release/bundle/deb/*.deb`
- CLI mandiri: `app/target/release/roughcut`

---

## Developer Tests & CLI

```bash
cd app
cargo test -p roughcut-core -p roughcut-cli

# Seleksi stokshot (1 bagian utuh per klip, urut nama file saat jam kamera reset)
cargo run -p roughcut-cli -- ~/Movies/stokshot --engine stockshot --sort name --fcpxml

# Jalankan CLI hasil build
cargo run -p roughcut-cli -- ~/Movies/shooting-wisuda
cargo run -p roughcut-cli -- ~/Movies/wawancara --engine gemini --lang id --orientation vertical --resolution 1080p --fit crop --loudnorm --fcpxml
```
