# Berkontribusi ke Roughcut Machine

Terima kasih sudah tertarik mencoba, men-fork, menguji, atau ikut memperbaiki **Roughcut Machine**!

---

## Cara Fork & Pull Request

1. Klik **Fork** di kanan atas halaman repositori `ginzagun/roughcut-machine` untuk membuat salinan di akun GitHub kamu.
2. Clone repositori fork milikmu ke komputer lokal:
   ```bash
   git clone https://github.com/<username-kamu>/roughcut-machine.git
   cd roughcut-machine
   git remote add upstream https://github.com/ginzagun/roughcut-machine.git
   ```
3. Buat branch baru yang deskriptif dari `main`:
   ```bash
   git checkout -b fix/nama-perbaikan    # atau feat/nama-fitur
   ```
4. Lakukan perubahan, tambahkan test jika relevan, lalu pastikan seluruh test lolos.
5. Commit rapi, push ke fork kamu, lalu buka **Pull Request** ke branch `main` di `ginzagun/roughcut-machine`.

---

## Struktur Proyek

- `app/` — Aplikasi desktop & CLI standalone (**Rust + Tauri v2**)
  - `app/crates/roughcut-core/` — Engine inti (dedup, CV filter, audio/silence, DeepFilterNet denoise, Gemini Transcribe 1 client, SRT, Shotlist, FCPXML, FFmpeg render) & integration tests (`app/crates/roughcut-core/tests/`)
  - `app/crates/roughcut-cli/` — Binary CLI `roughcut` berbasis Rust
  - `app/src-tauri/` & `app/frontend/` — Backend Tauri v2 dan UI desktop
  - `app/scripts/` — Script fetch sidecar statis (`fetch-ffmpeg.sh`) dan build installer (`build-macos.sh`, `build-linux.sh`)
- `roughcut/` — Implementasi **Python v2** (CLI `roughcut` & MCP server `roughcut-mcp`)
- `tests/` — Suite pengujian Python (`pytest`)
- `.github/workflows/ci.yml` — CI otomatis untuk `rust-tests` dan `python-tests`

---

## Setup Developer & Menjalankan Test

### 1. Rust Workspace (`app/`)

Prasyarat:
- Rust toolchain terbaru (`rustup`)
- `ffmpeg` dan `ffprobe` tersedia di `PATH` (misal `brew install ffmpeg` atau `sudo apt install ffmpeg`)
- *(Opsional, untuk fitur `--denoise` & build installer desktop)*: unduh sidecar statis (`ffmpeg`, `ffprobe`, `deep-filter`):
  ```bash
  cd app
  ./scripts/fetch-ffmpeg.sh
  ```

Menjalankan test Rust:
```bash
cd app
cargo test -p roughcut-core -p roughcut-cli
```

Build aplikasi desktop (butuh Node.js + npm; dan di Linux butuh `libwebkit2gtk-4.1-dev` dkk. sesuai `app/README.md`):
```bash
cd app
npm ci
./scripts/build-macos.sh   # atau ./scripts/build-linux.sh
```

### 2. Python v2 CLI & MCP Server (`roughcut/`)

Prasyarat: Python >= 3.10 dan `ffmpeg` di `PATH`.

```bash
python3 -m venv .venv
.venv/bin/pip install -e . pytest
.venv/bin/python -m pytest
```

---

## Aturan Penting Kontribusi

1. **Jangan pernah meng-commit data sensitif atau binary besar**:
   - API key (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, dll.), file `.env`, file media mentah (`*.mp4`, `*.mov`, `*.wav`), maupun sidecar binary (`app/src-tauri/binaries/*`).
2. **Sertakan test**:
   - Untuk setiap bugfix atau fitur baru, tambahkan/perbarui unit atau integration test di `app/crates/roughcut-core/tests/` dan/atau `tests/`.
   - Jangan gunakan jaringan eksternal atau API key asli di dalam unit test (gunakan mock / parser test).
3. **Pastikan CI hijau**:
   - Kedua job di `.github/workflows/ci.yml` (`rust-tests` dan `python-tests`) harus lulus sebelum PR di-merge.

---

## Melaporkan Bug & Request Fitur

- Gunakan template **Bug Report** saat membuka Issue jika menemukan crash, hasil potong salah, atau masalah build (sertakan OS/chip, versi app/CLI, langkah reproduksi, dan log).
- Gunakan template **Feature Request** untuk mengusulkan fitur baru, atau mulai diskusi di tab **Discussions**.
