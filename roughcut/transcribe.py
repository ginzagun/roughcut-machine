"""Speech-to-text with word timestamps.

Engines:
  mlx     - mlx-whisper large-v3-turbo (Apple Silicon, offline)
  gemini  - Google Gemini Transcribe 1 (`gemini-transcribe-1`, online, diarization + 93 langs)
  stockshot - no transcription; visual-only single clean shot per clip (offline)
  silence - no transcription; speech regions from ffmpeg silencedetect
  auto    - mlx -> silence (offline-first; use --engine gemini for online)
"""
from __future__ import annotations

import importlib.util
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path


MLX_REPO = "mlx-community/whisper-large-v3-turbo"
GEMINI_MODEL = "gemini-transcribe-1"

_LANG_BCP47 = {
    "id": "id-ID",
    "ar": "ar-SA",
    "en": "en-US",
    "ms": "ms-MY",
    "jv": "jv-ID",
    "su": "su-ID",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "zh": "zh-CN",
    "fr": "fr-FR",
    "de": "de-DE",
    "es": "es-ES",
    "tr": "tr-TR",
}


def resolve_gemini_api_key(explicit: str | None = None) -> str | None:
    """Resolve Gemini API key from argument, environment, or ~/.env / ~/.roughcut_env."""
    if explicit and explicit.strip():
        return explicit.strip()
    for env_key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    for env_path in (Path("~/.env").expanduser(), Path("~/.roughcut_env").expanduser()):
        if not env_path.is_file():
            continue
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                k = k.strip().removeprefix("export ").strip()
                if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
        except OSError:
            continue
    return None


def map_language_codes(lang: str | None) -> list[str] | None:
    """Convert roughcut language string (e.g. 'id', 'id,ar', 'auto') to BCP-47 list or None."""
    if not lang:
        return None
    s = lang.strip()
    if not s or s.lower() == "auto":
        return None
    out: list[str] = []
    for part in s.split(","):
        code = part.strip()
        if not code or code.lower() == "auto":
            continue
        if "-" in code or "_" in code:
            out.append(code.replace("_", "-"))
        else:
            out.append(_LANG_BCP47.get(code.lower(), code))
    return out or None


def local_mlx_model(repo: str = MLX_REPO) -> str | None:
    """Snapshot folder of an already-downloaded mlx model.

    The .app is launched from Finder without the shell's HF_HOME, so a repo id would make
    mlx-whisper hit the network (or re-download ~1.6 GB into ~/.cache). A local path skips that.
    ROUGHCUT_WHISPER_MODEL can point straight at a model folder.
    """
    override = os.environ.get("ROUGHCUT_WHISPER_MODEL", "")
    if override and (Path(override).expanduser() / "config.json").exists():
        return str(Path(override).expanduser())
    hubs = [os.environ.get("HF_HUB_CACHE", ""),
            os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else "",
            "~/models/huggingface/hub", "~/.cache/huggingface/hub"]
    folder = "models--" + repo.replace("/", "--")
    for h in hubs:
        if not h:
            continue
        snaps = Path(h).expanduser() / folder / "snapshots"
        if not snaps.is_dir():
            continue
        for snap in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if (snap / "config.json").exists() and any(
                    (snap / w).exists() for w in ("weights.safetensors", "weights.npz")):
                return str(snap)
    return None


def _default_model(engine: str) -> str | None:
    if engine == "mlx":
        return local_mlx_model() or MLX_REPO
    if engine == "gemini":
        return GEMINI_MODEL
    return None


# Filler-only prompt: primes Whisper to transcribe "eee/emm" without seeding real words that
# could hallucinate onto noisy/musical B-roll clips.
FILLER_PROMPT = {
    "id": "Eee, emm, eh, hmm, anu,",
    "en": "Uh, umm, hmm, er,",
}


def log(*a):
    print("[roughcut]", *a, file=sys.stderr, flush=True)


def progress(frac: float, msg: str = "") -> None:
    """Machine-readable progress line for the macOS app: `[roughcut] @progress 0.420 msg`."""
    frac = min(1.0, max(0.0, frac))
    print(f"[roughcut] @progress {frac:.3f} {msg}".rstrip(), file=sys.stderr, flush=True)


class _MlxPbar:
    """Stand-in for tqdm inside mlx_whisper: forwards frame progress to a callback."""

    def __init__(self, total=0, on_progress=None, **_):
        self.total, self.n, self.cb = max(1, int(total or 1)), 0, on_progress

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def update(self, k=1):
        self.n += k
        if self.cb:
            self.cb(min(1.0, self.n / self.total))


def extract_wav(src: Path, dst: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(dst)],
        check=True,
    )


def extract_mp3(src: Path, dst: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
         "-b:a", "48k", "-c:a", "libmp3lame", str(dst)],
        check=True,
    )


def _parse_offset(val) -> float:
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().rstrip("sS")
    try:
        return float(s)
    except ValueError:
        return 0.0


def _get(obj, key: str, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def parse_gemini_interaction(interaction) -> tuple[list[dict], str | None]:
    """Parse word-level timestamps & optional speaker tags from a Gemini Interactions response."""
    words: list[dict] = []
    texts: list[str] = []

    outputs = _get(interaction, "outputs", None) or []
    for out in outputs:
        otype = _get(out, "type", None)
        if otype and otype != "text":
            continue
        txt = _get(out, "text", None)
        if txt:
            texts.append(str(txt))
        anns = _get(out, "annotations", None) or []
        for ann in anns:
            atype = _get(ann, "type", None)
            if atype and atype != "word_info":
                continue
            wtxt = (_get(ann, "text", None) or _get(ann, "word", None) or "").strip()
            st = _parse_offset(_get(ann, "start_offset", None))
            en = _parse_offset(_get(ann, "end_offset", None))
            if not wtxt or en <= st:
                continue
            item = {"start": st, "end": en, "text": wtxt}
            spk = _get(ann, "speaker", None)
            if spk:
                item["speaker"] = str(spk)
            words.append(item)

    if not words:
        meta = _get(interaction, "transcription_metadata", None)
        if meta:
            for ann in _get(meta, "word_info", None) or []:
                wtxt = (_get(ann, "text", None) or _get(ann, "word", None) or "").strip()
                st = _parse_offset(_get(ann, "start_offset", None))
                en = _parse_offset(_get(ann, "end_offset", None))
                if not wtxt or en <= st:
                    continue
                item = {"start": st, "end": en, "text": wtxt}
                spk = _get(ann, "speaker", None)
                if spk:
                    item["speaker"] = str(spk)
                words.append(item)

    full_text = " ".join(texts).strip() or None
    return words, full_text


def available_engines() -> list[str]:
    """Order = preference for 'auto' (offline-first)."""
    eng = []
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            import mlx_whisper  # noqa: F401
            eng.append("mlx")
        except ImportError:
            pass
    if importlib.util.find_spec("google.genai") is not None:
        eng.append("gemini")
    eng.append("silence")
    eng.append("stockshot")
    return eng


def resolve_engine(engine: str) -> str:
    avail = available_engines()
    if engine == "auto":
        # Auto stays offline-first (mlx -> silence) so offline runs never unexpectedly hit the network.
        offline = [e for e in avail if e not in ("gemini", "stockshot")]
        return offline[0] if offline else avail[0]
    if engine not in avail:
        if engine == "gemini":
            raise RuntimeError("Engine 'gemini' butuh paket `google-genai`. Install: pip install google-genai.")
        raise RuntimeError(f"Engine '{engine}' tidak tersedia. Terpasang: {avail}. "
                           f"Install: pip install mlx-whisper (Mac Apple Silicon).")
    return engine


def _transcribe_gemini(wav: Path, model: str, lang: str | None, on_progress=None,
                       api_key: str | None = None, diarize: bool = True,
                       duration: float | None = None) -> list[dict]:
    from google import genai

    key = resolve_gemini_api_key(api_key)
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY tidak ditemukan. Set env `GEMINI_API_KEY`, simpan di `~/.env`, "
            "atau masukkan API key di aplikasi."
        )

    client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
    codes = map_language_codes(lang)
    use_diarize = diarize and (duration is None or duration <= 880.0)

    def _call(upload_path: Path) -> list[dict]:
        if on_progress:
            on_progress(0.25)
        uploaded = client.files.upload(file=str(upload_path))
        try:
            if on_progress:
                on_progress(0.55)
            tc: dict = {"timestamp_granularities": ["word"]}
            if codes:
                tc["language_codes"] = codes
            if use_diarize:
                tc["diarization_mode"] = "speaker"
            try:
                interaction = client.interactions.create(
                    model=model,
                    input=[{
                        "type": "audio",
                        "uri": uploaded.uri,
                        "mime_type": uploaded.mime_type or "audio/mpeg",
                    }],
                    generation_config={"transcription_config": tc},
                )
            except Exception:
                if use_diarize:
                    tc.pop("diarization_mode", None)
                    interaction = client.interactions.create(
                        model=model,
                        input=[{
                            "type": "audio",
                            "uri": uploaded.uri,
                            "mime_type": uploaded.mime_type or "audio/mpeg",
                        }],
                        generation_config={"transcription_config": tc},
                    )
                else:
                    raise
            if on_progress:
                on_progress(0.95)
            words, _ = parse_gemini_interaction(interaction)
            return words
        finally:
            name = getattr(uploaded, "name", None)
            if name:
                try:
                    client.files.delete(name=name)
                except Exception:
                    pass

    if wav.suffix.lower() == ".mp3":
        words = _call(wav)
    else:
        with tempfile.TemporaryDirectory() as td:
            mp3 = Path(td) / "audio.mp3"
            extract_mp3(wav, mp3)
            words = _call(mp3)

    if on_progress:
        on_progress(1.0)
    return words


def transcribe(wav: Path, engine: str, model: str | None, lang: str | None,
               on_progress=None, api_key: str | None = None, diarize: bool = True,
               duration: float | None = None) -> list[dict]:
    """Return list of {"start","end","text", ("speaker")} word dicts (seconds, clip-relative).

    `on_progress(frac)` is called with 0..1 while the clip is being transcribed."""
    model = model or _default_model(engine)
    prompt = FILLER_PROMPT.get(lang or "", None)
    words: list[dict] = []

    if engine == "mlx":
        import mlx_whisper
        mod = sys.modules.get("mlx_whisper.transcribe")
        old_tqdm = getattr(mod, "tqdm", None)
        if mod is not None and old_tqdm is not None:
            mod.tqdm = type("tqdm_shim", (), {"tqdm": staticmethod(
                lambda total=0, **k: _MlxPbar(total, on_progress))})
        kw = dict(path_or_hf_repo=model, word_timestamps=True, language=lang,
                  initial_prompt=prompt, condition_on_previous_text=False, verbose=False)
        try:
            try:
                res = mlx_whisper.transcribe(str(wav), **kw)
            except TypeError:
                res = mlx_whisper.transcribe(str(wav), path_or_hf_repo=model, word_timestamps=True,
                                             language=lang)
        finally:
            if mod is not None and old_tqdm is not None:
                mod.tqdm = old_tqdm
        for seg in res.get("segments", []):
            seg_words = seg.get("words", []) or []
            if seg.get("no_speech_prob", 0.0) > 0.7:
                avg_p = sum(float(w.get("probability", 1.0)) for w in seg_words) / max(1, len(seg_words))
                if avg_p < 0.5:
                    continue
            for w in seg_words:
                words.append({"start": float(w["start"]), "end": float(w["end"]), "text": w["word"].strip()})

    elif engine == "gemini":
        words = _transcribe_gemini(
            wav, model or GEMINI_MODEL, lang, on_progress=on_progress,
            api_key=api_key, diarize=diarize, duration=duration,
        )

    else:
        raise ValueError(f"transcribe() tidak dipakai untuk engine {engine}")

    return [w for w in words if w["end"] > w["start"] and w["text"]]
