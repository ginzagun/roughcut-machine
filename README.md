# Roughcut Machine v2

Lempar folder rekaman mentah, keluar **3 produk turunan** siap pakai & siap edit headless:

1. **`*_roughcut.mp4`** — 1 file video roughcut utuh, default **H.265/HEVC (`hvc1`)** hemat storage tapi tetap tajam hingga 4K (pilihan Orientasi × Ukuran × Pad/Crop).
2. **`*_roughcut.srt`** — Subtitle sesuai timeline hasil potong (mendukung label pembicara saat diarization aktif).
3. **`*_shotlist.json` & `*_shotlist.md`** — Shotlist terstruktur yang menautkan setiap shot (`S001`, `S002`, ...) dengan timecode output, sumber klip, nomor cue SRT, transkrip, pembicara, dan metrik visual untuk editing headless / penyusunan naskah.

Ditambah opsional **`*_roughcut.fcpxml`** (timeline DaVinci Resolve) dan **`*_report.md`** (daftar potongan, duplikat, dan penghematan MB/GB).

---

## Arsitektur Repo

- **`app/` — Standalone Desktop + CLI (Rust + Tauri v2, v2.1.0)**: aplikasi utama lintas-platform (`macOS Apple Silicon` & `Linux`) yang membundel `ffmpeg`, `ffprobe`, dan `deep-filter` statis di dalam `.dmg`/`.AppImage`/`.deb`. Mendukung mode **Stokshot** (`--engine stockshot`, 1 bagian visual bersih terpanjang ≥ 2,5 dtk + pangkas ayunan awal/akhir), mode **Offline Jeda Audio** (`--engine silence`), dan mode **Online `gemini-transcribe-1`** (hapus filler & retake, SRT pembicara, Shotlist).
- **`roughcut/` — Python v2 CLI & MCP Server**: CLI Python (`roughcut`) dan MCP server (`roughcut-mcp`) dengan dukungan `mlx-whisper` (Apple Silicon lokal) maupun `gemini-transcribe-1` (via `google-genai`).

---

## Yang Dibuang Otomatis

- **File duplikat**: duplikat persis (SHA-256) & duplikat visual hasil copy/re-encode (dHash 3 frame; kualitas tertinggi dipertahankan).
- **Jeda panjang** (default > 0,45 detik) & potong antar kalimat.
- **Filler** (`eee`, `emm`, `hmm`, `anu`) & **Retake** (take awal dibuang, **take terakhir** dipakai).
- **Layar blank/hitam**, **blur**, **klip ketekan** (< 0,8 detik), & **"kata hantu"** transkrip.
- **B-roll goyang/terayun ≥ 3 detik** & **ayunan awal/akhir kamera** (saat mulai/berhenti merekam, jika filter **Goyang** aktif).
- **Shot *unpurpose***: terlalu silau (*overexposed*), terlalu gelap, lensa tertutup jari, dan bidang polos kosong (langit/lantai/tembok).

---

## Download Installer Siap Pakai (macOS `.dmg`)

Unduh installer macOS Apple Silicon (`.dmg`) langsung dari halaman **GitHub Releases** di repo ini:
- **`Roughcut Machine v2_2.1.0_aarch64.dmg`** (`v2.1.0`) — Standalone Rust + Tauri v2 lengkap dengan mode **Stokshot** (1 bagian utuh per klip + pangkas ayunan awal/akhir), **Urutan Klip** (`Waktu Rekam` / `Nama File`), `gemini-transcribe-1`, DeepFilterNet denoise, SRT, Shotlist, dan FCPXML akurat.
- **`Roughcut Machine (Offline)_0.2.0_aarch64.dmg`** (`v0.2.0-offline`) — Versi offline ringan tanpa AI/API key.

**Catatan buka pertama kali di macOS (Gatekeeper, karena belum notarized Apple Developer ID):**
Seret aplikasi ke `/Applications`, lalu jalankan sekali di Terminal (atau klik kanan → Open):
```bash
xattr -dr com.apple.quarantine "/Applications/Roughcut Machine v2.app"
```

---

## Developer Quickstart & Tests

### 1. Rust Workspace & Tauri v2 Desktop (`app/`)

Prasyarat: Rust toolchain (`rustup`), Node.js + npm.

```bash
# Jalankan unit & integration tests Rust
cd app
cargo test -p roughcut-core -p roughcut-cli

# Build aplikasi desktop + CLI (otomatis unduh sidecar statis ffmpeg/ffprobe/deep-filter)
npm ci
./scripts/build-macos.sh   # atau ./scripts/build-linux.sh di Linux
```

### 2. Python v2 CLI & MCP Server (`roughcut/`)

Prasyarat: Python >= 3.10 dan `ffmpeg` di PATH.

```bash
python3 -m venv .venv
.venv/bin/pip install -e . pytest
.venv/bin/pytest
```

### Pemakaian CLI (Python / Rust)

```bash
# Proses folder rekaman dengan Gemini Transcribe 1 + HEVC + SRT + Shotlist
export GEMINI_API_KEY="your-key"
roughcut ~/Movies/wawancara --engine gemini --lang id --codec hevc

# Mode stokshot (1 bagian bersih utuh ≥ 2,5 dtk per klip, urut nama file saat jam kamera reset)
roughcut ~/Movies/stokshot --engine stockshot --sort name --fcpxml

# Mode cepat tanpa transkrip (tetap buang duplikat/goyang/unpurpose/jeda)
roughcut ~/Movies/shooting --lite --no-fcpxml

# Vertikal 9:16 1080p + normalisasi audio -14 LUFS + denoise DeepFilterNet
roughcut ~/Movies/shooting --orientation vertical --resolution 1080p --fit crop --loudnorm --denoise
```

---

## Kontribusi & Lisensi

Kontribusi dari developer lain sangat terbuka! Silakan baca panduan lengkap fork, setup test, dan Pull Request di [CONTRIBUTING.md](CONTRIBUTING.md).

Proyek ini dirilis di bawah lisensi [MIT](LICENSE).
