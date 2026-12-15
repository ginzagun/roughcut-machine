"""Optional speech cleanup with DeepFilterNet (Rust CLI `deep-filter`, `deepFilter`, or python `df`)."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .transcribe import log


def _cli_bin() -> str | None:
    return shutil.which("deep-filter") or shutil.which("deepFilter")


def available() -> str | None:
    if _cli_bin():
        return "cli"
    if importlib.util.find_spec("df") is not None:
        return "python"
    return None


def denoise_clip(src: Path, cache_dir: Path, atten_db: float | None = None) -> Path:
    """Return a 48 kHz mono WAV of the clip's audio with noise removed (cached, delay-compensated)."""
    mode = available()
    if not mode:
        raise RuntimeError("DeepFilterNet tidak ditemukan (butuh binary `deep-filter` atau `pip install deepfilternet`).")
    cache_dir.mkdir(parents=True, exist_ok=True)
    st = src.stat()
    key = hashlib.sha1(f"{src}|{st.st_size}|{st.st_mtime}|{atten_db}".encode()).hexdigest()[:16]
    out = cache_dir / f"{key}_df.wav"
    if out.exists():
        return out
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "in.wav"
        out_dir = Path(td) / "out"
        out_dir.mkdir()
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "48000",
                        "-c:a", "pcm_s16le", str(raw)], check=True)
        if mode == "cli":
            cmd = [_cli_bin(), "-D", "-o", str(out_dir)]
            if atten_db is not None:
                cmd += ["-a", str(atten_db)]
            r = subprocess.run(cmd + [str(raw)], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"deep-filter gagal:\n{r.stderr[-1000:]}")
            produced = list(out_dir.glob("*.wav"))
            if not produced:
                raise RuntimeError("deep-filter tidak menghasilkan file")
            shutil.move(str(produced[0]), out)
        else:
            with contextlib.redirect_stdout(sys.stderr):
                from df.enhance import enhance, init_df, load_audio, save_audio
                model, state, _ = init_df()
                audio, _ = load_audio(str(raw), sr=state.sr())
                enhanced = enhance(model, state, audio, atten_lim_db=atten_db)
                save_audio(str(out), enhanced, state.sr())
    log(f"  denoise: {src.name}")
    return out
