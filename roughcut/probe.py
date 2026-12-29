"""Media probing helpers (ffprobe)."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field, replace
from datetime import datetime
from fractions import Fraction
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".mts", ".m2ts", ".avi", ".webm", ".3gp"}

STANDARD_FPS = [
    Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001),
    Fraction(30), Fraction(48), Fraction(50), Fraction(60000, 1001), Fraction(60),
    Fraction(100), Fraction(120000, 1001), Fraction(120),
]


@dataclass
class Clip:
    path: Path
    duration: float
    has_video: bool
    has_audio: bool
    width: int = 1920
    height: int = 1080
    fps: Fraction = Fraction(30)
    timecode_start: float = 0.0  # seconds, from embedded timecode (camera files)
    creation_time: str | None = None
    audio_channels: int = 2
    file_size: int = 0
    codec_name: str | None = None
    extra: dict = field(default_factory=dict)


def _frac(s: str | None) -> Fraction | None:
    try:
        f = Fraction(s)
        return f if f > 0 else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def snap_fps(f: Fraction | None) -> Fraction:
    if not f:
        return Fraction(30)
    best = min(STANDARD_FPS, key=lambda s: abs(float(s) - float(f)))
    if abs(float(best) - float(f)) / float(best) < 0.02:
        return best
    return Fraction(round(float(f)))


def _rotation(stream: dict) -> int:
    rot = stream.get("tags", {}).get("rotate")
    if rot is not None:
        try:
            return int(float(rot))
        except ValueError:
            pass
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            try:
                return int(float(sd["rotation"]))
            except (TypeError, ValueError):
                pass
    return 0


def _tc_to_seconds(tc: str, fps: Fraction) -> float:
    try:
        parts = tc.replace(";", ":").split(":")
        h, m, s, fr = (int(p) for p in parts)
        nominal = round(float(fps))
        frames = ((h * 60 + m) * 60 + s) * nominal + fr
        return frames / float(fps)
    except Exception:
        return 0.0


_PROBE_CACHE: dict[tuple[Path, int, int], Clip] = {}


def _creation_ts(ct: str | None) -> float | None:
    if not ct:
        return None
    try:
        return datetime.fromisoformat(ct.strip().replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def probe(path: str | Path) -> Clip:
    path = Path(path).expanduser().resolve()
    st = path.stat()
    ck = (path, st.st_size, st.st_mtime_ns)
    if ck in _PROBE_CACHE:
        return replace(_PROBE_CACHE[ck], extra=dict(_PROBE_CACHE[ck].extra))
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    d = json.loads(out)
    streams = d.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"
              and not s.get("disposition", {}).get("attached_pic")), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = d.get("format", {})
    dur = float(fmt.get("duration") or (v or a or {}).get("duration") or 0.0)

    clip = Clip(path=path, duration=dur, has_video=v is not None, has_audio=a is not None,
                file_size=st.st_size)
    clip.creation_time = (fmt.get("tags", {}) or {}).get("creation_time")
    if a:
        clip.audio_channels = int(a.get("channels") or 2)
    if v:
        w, h = int(v.get("width") or 1920), int(v.get("height") or 1080)
        if abs(_rotation(v)) % 180 == 90:
            w, h = h, w
        clip.width, clip.height = w, h
        clip.codec_name = v.get("codec_name")
        clip.fps = snap_fps(_frac(v.get("avg_frame_rate")) or _frac(v.get("r_frame_rate")))
        v_dur = None
        if v.get("duration") is not None:
            try:
                vd = float(v["duration"])
                if vd > 0:
                    v_dur = vd
            except (TypeError, ValueError):
                pass
        if v_dur is None and v.get("nb_frames") is not None:
            try:
                nf = int(str(v["nb_frames"]).strip())
                if nf > 0:
                    v_dur = nf / float(clip.fps)
            except (TypeError, ValueError):
                pass
        if v_dur is not None:
            clip.duration = v_dur
        tc = (v.get("tags", {}) or {}).get("timecode") or (fmt.get("tags", {}) or {}).get("timecode")
        if not tc:
            for s in streams:
                tc = (s.get("tags", {}) or {}).get("timecode")
                if tc:
                    break
        if tc:
            clip.timecode_start = _tc_to_seconds(tc, clip.fps)
    _PROBE_CACHE[ck] = clip
    return replace(clip, extra=dict(clip.extra))


def collect_inputs(inputs: list[str | Path], sort: str = "time") -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = Path(item).expanduser()
        if p.is_dir():
            files += [f for f in p.iterdir()
                      if f.suffix.lower() in VIDEO_EXTS and not f.name.startswith(".")
                      and not f.name.endswith("_roughcut.mp4")]
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Input tidak ditemukan: {p}")
    seen, uniq = set(), []
    for f in files:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            uniq.append(r)
    if sort == "name":
        return sorted(uniq, key=lambda f: f.name.lower())
    if sort == "none":
        return uniq
    # "time": embedded creation_time (epoch), else file mtime, tie-break by name
    def key(f: Path):
        ts = None
        try:
            ts = _creation_ts(probe(f).creation_time)
        except Exception:
            pass
        return (ts if ts is not None else f.stat().st_mtime, f.name.lower())
    return sorted(uniq, key=key)
