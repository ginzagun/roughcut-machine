"""Exports: FCPXML timeline (DaVinci Resolve / Final Cut), speaker-aware SRT subtitles."""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import escape

from .probe import Clip


def _t(frames: int, fps: Fraction) -> str:
    if frames == 0:
        return "0s"
    t = Fraction(frames) / fps
    return f"{t.numerator}/{t.denominator}s"


def _fd(fps: Fraction) -> str:
    fd = 1 / fps
    return f"{fd.numerator}/{fd.denominator}s"


def write_fcpxml(segments: list[dict], clips: list[Clip], out: Path, name: str,
                 w: int, h: int, fps: Fraction) -> Path:
    res, fmts, formats = [], [], {}

    def fmt_id(cw, ch, cf):
        key = (cw, ch, cf)
        if key not in formats:
            fid = f"r{len(formats) + 1}"
            formats[key] = fid
            fmts.append(f'    <format id="{fid}" frameDuration="{_fd(cf)}" width="{cw}" height="{ch}"/>')
        return formats[key]

    seq_fmt = fmt_id(w, h, fps)
    used = sorted({s["clip_idx"] for s in segments})
    asset_ids = {}
    n_res = 100
    for ci in used:
        c = clips[ci]
        f = fmt_id(c.width, c.height, c.fps)
        aid = f"r{n_res}"
        n_res += 1
        asset_ids[ci] = aid
        tc_f = round(c.timecode_start * c.fps)
        max_end = max(round(s["start"] * c.fps) + math.ceil(Fraction(s["frames"]) / fps * c.fps)
                      for s in segments if s["clip_idx"] == ci)
        exact_f = c.duration * float(c.fps)
        base_f = round(exact_f) if abs(exact_f - round(exact_f)) < 0.05 else math.ceil(exact_f)
        dur_f = max(1, base_f, max_end)
        src = "file://" + quote(c.path.as_posix())
        res.append(
            f'    <asset id="{aid}" name="{escape(c.path.name)}" start="{_t(tc_f, c.fps)}" '
            f'duration="{_t(dur_f, c.fps)}" hasVideo="{int(c.has_video)}" format="{f}" '
            f'hasAudio="{int(c.has_audio)}" audioSources="1" audioChannels="{c.audio_channels}" audioRate="48000">\n'
            f'      <media-rep kind="original-media" src="{escape(src)}"/>\n'
            f'    </asset>')

    spine, off = [], 0
    for s in segments:
        c = clips[s["clip_idx"]]
        tc_f = round(c.timecode_start * c.fps)
        st = tc_f + round(s["start"] * c.fps)
        spine.append(
            f'          <asset-clip ref="{asset_ids[s["clip_idx"]]}" name="{escape(c.path.name)}" '
            f'offset="{_t(off, fps)}" start="{_t(st, c.fps)}" duration="{_t(s["frames"], fps)}" tcFormat="NDF"/>')
        off += s["frames"]

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.9">
  <resources>
{chr(10).join(fmts + res)}
  </resources>
  <library>
    <event name="Roughcut">
      <project name="{escape(name)}">
        <sequence format="{seq_fmt}" duration="{_t(off, fps)}" tcStart="0s" tcFormat="NDF" audioLayout="stereo" audioRate="48k">
          <spine>
{chr(10).join(spine)}
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
"""
    out.write_text(xml, encoding="utf-8")
    return out


def _srt_ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_speaker_label(spk: str | None) -> str | None:
    if not spk:
        return None
    s = spk.strip()
    if s.lower().startswith("spk_"):
        num = s[4:]
        if num.isdigit():
            return f"Speaker {num}"
    return s


def build_srt_cues(segments: list[dict], analyses, fps: Fraction,
                   max_chars: int = 42, max_dur: float = 3.5) -> list[dict]:
    """Map kept words onto the output timeline and group into structured subtitle cues."""
    items = []
    off = 0.0
    prev_end = None
    prev_spk = None
    speakers_seen: set[str] = set()
    for s in segments:
        a, b = s["start"], s["start"] + s["frames"] / float(fps)
        for w in analyses[s["clip_idx"]].words:
            if w["status"] != "keep" or not w["text"]:
                continue
            mid = (w["start"] + w["end"]) / 2
            if a <= mid < b:
                spk = _format_speaker_label(w.get("speaker"))
                if spk:
                    speakers_seen.add(spk)
                brk = (prev_end is None or w["start"] - prev_end > 0.35
                       or (spk and prev_spk and spk != prev_spk))
                items.append((
                    off + max(0.0, w["start"] - a),
                    off + min(b, w["end"]) - a,
                    w["text"],
                    brk,
                    spk,
                ))
                prev_end = w["end"]
                prev_spk = spk
        off += s["frames"] / float(fps)
        prev_end = None
        prev_spk = None
    if not items:
        return []

    cues: list[dict] = []
    cur: dict | None = None
    for st, en, tx, brk, spk in items:
        if cur and (brk or cur["text"].rstrip()[-1:] in ".?!"
                    or len(cur["text"]) + 1 + len(tx) > max_chars
                    or en - cur["start"] > max_dur):
            cues.append(cur)
            cur = None
        if cur is None:
            cur = {"start": st, "end": en, "text": tx, "speaker": spk}
        else:
            cur["end"] = en
            cur["text"] = cur["text"] + " " + tx
            if not cur["speaker"] and spk:
                cur["speaker"] = spk
    if cur:
        cues.append(cur)

    multi_speaker = len(speakers_seen) > 1
    out_cues: list[dict] = []
    for idx, c in enumerate(cues, 1):
        end_t = max(c["end"], c["start"] + 0.3)
        raw_text = c["text"].strip()
        display = f"[{c['speaker']}] {raw_text}" if (multi_speaker and c["speaker"]) else raw_text
        out_cues.append({
            "index": idx,
            "start": round(c["start"], 3),
            "end": round(end_t, 3),
            "text": raw_text,
            "display_text": display,
            "speaker": c["speaker"],
        })
    return out_cues


def write_srt_with_cues(segments: list[dict], analyses, fps: Fraction, out: Path,
                        max_chars: int = 42, max_dur: float = 3.5) -> tuple[Path | None, list[dict]]:
    cues = build_srt_cues(segments, analyses, fps, max_chars=max_chars, max_dur=max_dur)
    if not cues:
        return None, []
    lines = [
        f"{c['index']}\n{_srt_ts(c['start'])} --> {_srt_ts(c['end'])}\n{c['display_text']}\n"
        for c in cues
    ]
    out.write_text("\n".join(lines), encoding="utf-8")
    return out, cues


def write_srt(segments: list[dict], analyses, fps: Fraction, out: Path,
              max_chars: int = 42, max_dur: float = 3.5) -> Path | None:
    """Map kept words onto the output timeline and write an SRT subtitle file."""
    path, _ = write_srt_with_cues(segments, analyses, fps, out, max_chars=max_chars, max_dur=max_dur)
    return path
