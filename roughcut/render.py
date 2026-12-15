"""Render kept segments into one storage-efficient high-quality MP4 with ffmpeg."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

from .transcribe import log

_ENC_CACHE: dict[str, str] = {}


def pick_encoder(codec: str = "hevc") -> str:
    codec = (codec or "hevc").lower()
    if codec in _ENC_CACHE:
        return _ENC_CACHE[codec]
    encs = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    is_mac = platform.system() == "Darwin"
    if codec == "hevc":
        if is_mac and "hevc_videotoolbox" in encs:
            enc = "hevc_videotoolbox"
        elif "libx265" in encs:
            enc = "libx265"
        elif is_mac and "h264_videotoolbox" in encs:
            enc = "h264_videotoolbox"
        elif "libx264" in encs:
            enc = "libx264"
        else:
            enc = "mpeg4"
    else:
        if is_mac and "h264_videotoolbox" in encs:
            enc = "h264_videotoolbox"
        elif "libx264" in encs:
            enc = "libx264"
        else:
            enc = "mpeg4"
    _ENC_CACHE[codec] = enc
    return enc


def _venc_args(enc: str, w: int, h: int, fps: Fraction) -> list[str]:
    is_mac = platform.system() == "Darwin"
    if enc == "hevc_videotoolbox":
        return ["-c:v", "hevc_videotoolbox", "-q:v", "65", "-profile:v", "main",
                "-tag:v", "hvc1", "-allow_sw", "1"]
    if enc == "libx265":
        return ["-c:v", "libx265", "-preset", "medium" if is_mac else "fast", "-crf", "21",
                "-tag:v", "hvc1", "-x265-params", "log-level=error"]
    if enc == "h264_videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-q:v", "68", "-profile:v", "high", "-allow_sw", "1"]
    if enc == "libx264":
        return ["-c:v", "libx264", "-preset", "fast", "-crf", "19", "-threads", "2"]
    return ["-c:v", enc, "-q:v", "2"]


def render_segment(seg: dict, dst: Path, w: int, h: int, fps: Fraction, enc: str, fit: str = "pad") -> None:
    n = seg["frames"]
    d = n / float(fps)
    # Software decode on seeked inputs avoids VideoToolbox seek frame glitches.
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{seg['start']:.6f}", "-t", f"{d + 0.5:.6f}", "-i", str(seg["src"])]
    has_audio = seg["has_audio"]
    a_in = "[0:a]"
    if seg.get("audio_src"):  # denoised audio track
        cmd += ["-ss", f"{seg['start']:.6f}", "-t", f"{d + 0.5:.6f}", "-i", str(seg["audio_src"])]
        a_in = "[1:a]"
    elif not has_audio:
        cmd += ["-f", "lavfi", "-t", f"{d + 0.5:.6f}", "-i", "anullsrc=r=48000:cl=stereo"]
        a_in = "[1:a]"
    fade = min(0.012, d / 4)
    frame = (f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}" if fit == "crop" else
             f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black")
    vf = (f"[0:v]{frame},setsar=1,fps={fps},format=yuv420p,"
          f"trim=end_frame={n},setpts=PTS-STARTPTS[v]")
    af = (f"{a_in}aformat=sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS,"
          f"apad,atrim=0:{d:.6f},afade=t=in:d={fade:.4f},afade=t=out:st={max(0, d - fade):.6f}:d={fade:.4f}[a]")
    cmd += ["-filter_complex", f"{vf};{af}", "-map", "[v]", "-map", "[a]",
            *_venc_args(enc, w, h, fps), "-frames:v", str(n),
            "-c:a", "pcm_s16le", "-video_track_timescale", str(fps.numerator * 10), str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 and enc in ("hevc_videotoolbox", "h264_videotoolbox"):
        sw = "libx265" if enc == "hevc_videotoolbox" else "libx264"
        i = cmd.index("-c:v")
        j = cmd.index("-frames:v")
        cmd[i:j] = _venc_args(sw, w, h, fps)
        r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg gagal di segmen {seg['src'].name} @ {seg['start']:.2f}s:\n{r.stderr[-1500:]}")


def render(segments: list[dict], out: Path, w: int, h: int, fps: Fraction,
           loudnorm: bool = False, workers: int | None = None, fit: str = "pad",
           on_progress=None, codec: str = "hevc") -> Path:
    if not segments:
        raise RuntimeError("Tidak ada segmen untuk dirender.")
    tmp = out.parent / f".{out.stem}_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    enc = pick_encoder(codec)
    if workers is None:
        workers = 3 if enc.endswith("videotoolbox") else max(2, (os.cpu_count() or 4) // 2)
    log(f"Render {len(segments)} segmen ({enc}, {workers} worker) -> {w}x{h} @ {float(fps):.3f}fps")
    parts = [tmp / f"seg_{i:05d}.mov" for i in range(len(segments))]
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(render_segment, s, p, w, h, fps, enc, fit): i for i, (s, p) in enumerate(zip(segments, parts))}
        for f in as_completed(futs):
            f.result()
            done += 1
            if on_progress:
                on_progress(0.9 * done / len(segments), f"Render segmen {done}/{len(segments)}")
            if done % 20 == 0 or done == len(segments):
                log(f"  segmen {done}/{len(segments)}")
    if on_progress:
        on_progress(0.9, "Gabung segmen" + (" + normalisasi audio" if loudnorm else ""))
    lst = tmp / "list.txt"
    lst.write_text("".join("file '" + p.as_posix().replace("'", r"'\''") + "'\n" for p in parts),
                   encoding="utf-8")
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
           "-c:v", "copy"]
    if enc in ("hevc_videotoolbox", "libx265"):
        cmd += ["-tag:v", "hvc1"]
    cmd += ["-c:a", "aac", "-b:a", "256k"]
    if loudnorm:
        cmd += ["-af", "loudnorm=I=-14:TP=-1.0:LRA=11"]
    cmd += ["-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg concat gagal:\n{r.stderr[-1500:]}")
    shutil.rmtree(tmp, ignore_errors=True)
    return out
