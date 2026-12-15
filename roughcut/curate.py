"""AI shot curation: a local vision model (MiniCPM-V 4.7 via `optiq serve`) judges b-roll frames.

Catches what motion/blur numbers cannot: camera calmly pointed at the sky or the ground, a finger
over the lens, the subject out of frame, an accidental tilt. One frame per `step` seconds is
scored 1-5; a stretch of low scores lasting >= `min_bad` seconds is cut.
"""
from __future__ import annotations

import base64
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from .probe import Clip

MODEL_CANDIDATES = ["~/models/MiniCPM-V-4.7-REAP-19B"]
PORT = int(os.environ.get("ROUGHCUT_VLM_PORT", "8765"))
BAD_SCORE = 2          # score <= this counts as unusable

PROMPT = (
    "You are a professional video editor choosing B-roll for a school's social media video. "
    "Judge ONLY whether this single frame is usable in the final edit.\n"
    "Unusable (score 1-2): camera pointing at the sky, ground or floor with no real subject; "
    "lens covered by a finger, hand or object; accidental strong tilt; heavy motion blur or out of "
    "focus; main subject cut off or missing; nearly black or blown-out white.\n"
    "Usable (score 3-5): a clear subject (people, animals, an activity, a place) reasonably "
    "framed, even if the composition is simple.\n"
    'Reply with JSON only: {"score": <1-5>, "reason": "<2-5 words>"}. '
    "The reason describes what YOU see in THIS frame, in Bahasa Indonesia only (no English, no "
    'Chinese). Style examples for bad frames: "menyorot langit", "lensa tertutup jari", '
    '"miring tanpa objek".'
)


def find_model() -> str | None:
    for c in [os.environ.get("ROUGHCUT_VLM_MODEL", "")] + MODEL_CANDIDATES:
        if c and (Path(c).expanduser() / "config.json").exists():
            return str(Path(c).expanduser())
    return None


def parse_verdict(text: str) -> tuple[int | None, str]:
    """Pull (score, reason) out of a model reply; tolerant of <think> blocks and code fences."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text))):
        try:
            d = json.loads(m.group(0))
        except ValueError:
            continue
        try:
            score = int(round(float(d.get("score"))))
        except (TypeError, ValueError):
            continue
        if 1 <= score <= 5:
            return score, str(d.get("reason", "")).strip()
    m = re.search(r"score\D{0,5}([1-5])\b\s*[-:,.]?\s*(.*)", text, flags=re.I)
    if m:
        return int(m.group(1)), m.group(2).strip()[:60]
    return None, ""


def _frames(clip: Clip, step: float, td: Path) -> list[tuple[float, Path]]:
    """One small JPEG every `step` s; frame i sits at t = i*step + step/2 (middle of its slot)."""
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(clip.path), "-an", "-sn",
         "-vf", f"fps=1/{step},scale='if(gt(iw,ih),640,-2)':'if(gt(iw,ih),-2,640)'",
         "-q:v", "4", str(td / "f_%05d.jpg")],
        check=True,
    )
    files = sorted(td.glob("f_*.jpg"))
    return [(round(i * step + step / 2, 3), f) for i, f in enumerate(files)
            if i * step + step / 2 < clip.duration]


def curate_clip(clip: Clip, judge, step: float = 1.0, min_bad: float = 2.0,
                skip: list[tuple[float, float]] | None = None, on_progress=None, on_verdict=None
                ) -> list[tuple[float, float, str]]:
    """`judge(t, jpeg_bytes) -> (score|None, reason)`. Returns [(start, end, reason)] to cut.
    `on_verdict(t, score, reason)` sees every frame's verdict (logging)."""
    skip = skip or []
    with tempfile.TemporaryDirectory() as td:
        frames = [(t, f) for t, f in _frames(clip, step, Path(td))
                  if not any(a <= t < b for a, b in skip)]
        verdicts = []
        for k, (t, f) in enumerate(frames):
            score, why = judge(t, f.read_bytes())
            if on_verdict:
                on_verdict(t, score, why)
            verdicts.append((t, score is not None and score <= BAD_SCORE, why))
            if on_progress:
                on_progress((k + 1) / max(1, len(frames)))
    out, run = [], []

    def flush():
        if run and (run[-1][0] - run[0][0] + step) >= min_bad - 1e-6:
            a = max(0.0, run[0][0] - step / 2)
            b = min(clip.duration, run[-1][0] + step / 2)
            reasons = [w for _, _, w in run if w]
            out.append((round(a, 2), round(b, 2), max(set(reasons), key=reasons.count) if reasons else ""))

    for v in verdicts:
        if v[1] and (not run or v[0] - run[-1][0] <= step * 1.01):
            run.append(v)
        else:
            flush()
            run = [v] if v[1] else []
    flush()
    return out


class OptiqVLM:
    """Runs `optiq serve` for the local MiniCPM-V model (or reuses one already on PORT)."""

    def __init__(self, model_path: str, port: int = PORT, log=None):
        self.model, self.port, self.log = model_path, port, log or (lambda *_: None)
        self.proc: subprocess.Popen | None = None
        self.last_raw = ""
        self.url = f"http://127.0.0.1:{port}"

    def _ready(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/v1/models", timeout=2) as r:
                return r.status == 200
        except Exception:  # noqa: BLE001
            return False

    def start(self, timeout: float = 420) -> None:
        if self._ready():
            self.log("Server AI sudah jalan, dipakai ulang.")
            return
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", self.port)) == 0:
                raise RuntimeError(f"Port {self.port} dipakai aplikasi lain; set ROUGHCUT_VLM_PORT.")
        cmd = [sys.executable, "-m", "optiq.cli", "serve", "--model", self.model,
               "--port", str(self.port), "--max-concurrent", "1"]
        kv = Path(self.model) / "kv_config.json"
        if kv.exists():
            cmd += ["--kv-config", str(kv)]
        self.logfile = tempfile.NamedTemporaryFile(prefix="roughcut_optiq_", suffix=".log", delete=False)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=self.logfile,
                                     stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"optiq serve berhenti (kode {self.proc.returncode}); log: {self.logfile.name}")
            if self._ready():
                return
            time.sleep(1.0)
        self.stop()
        raise RuntimeError(f"Model AI tidak siap dalam {timeout:.0f}s; log: {self.logfile.name}")

    def judge(self, _t: float, jpeg: bytes) -> tuple[int | None, str]:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
                {"type": "text", "text": PROMPT},
            ]}],
            "max_tokens": 300, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    msg = json.loads(r.read())["choices"][0]["message"]
                self.last_raw = " | ".join(f"{k}={str(msg.get(k))[:400]!r}" for k in
                                           ("content", "reasoning", "reasoning_content") if msg.get(k))
                # with thinking on, MiniCPM-V may answer inside `reasoning` and leave content empty
                for field in ("content", "reasoning", "reasoning_content"):
                    verdict = parse_verdict(msg.get(field) or "")
                    if verdict[0] is not None:
                        return verdict
                return None, ""
            except Exception as e:  # noqa: BLE001
                self.last_raw = f"error: {e}"
                if attempt:
                    self.log(f"  AI gagal menilai frame: {e}")
        return None, ""

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
