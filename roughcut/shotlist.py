"""Headless-editing Shotlist generator (*_shotlist.json + *_shotlist.md).

Links every shot inside the unified roughcut MP4 with source clip timestamps,
SRT cue numbers, word-level transcript, speaker labels, and visual metadata.
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from .export import _format_speaker_label


def _tc(t: float) -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _orientation_label(w: int, h: int) -> str:
    if w > h:
        return "horizontal"
    if h > w:
        return "vertical"
    return "square"


def _suggest_role(kind: str, dur: float, motion_level: str, speakers: list[str]) -> str:
    if kind == "speech":
        return "interview" if len(speakers) > 1 or dur >= 4.0 else "narration"
    if motion_level == "static":
        return "broll_detail"
    if dur >= 4.0:
        return "broll_establishing"
    return "broll_action"


def _window_stats(stats: dict, a: float, b: float) -> tuple[float, float, str]:
    wins = [w for w in (stats.get("windows") or []) if w["t1"] > a and w["t0"] < b]
    if wins:
        sharp = sum(w["sharpness"] for w in wins) / len(wins)
        bright = sum(w["brightness"] for w in wins) / len(wins)
        mot = sum(w["motion"] for w in wins) / len(wins)
    else:
        sharp = float(stats.get("avg_sharpness", 0.0))
        bright = float(stats.get("avg_brightness", 0.0))
        mot = float(stats.get("avg_motion", 0.0))
    mlevel = "static" if mot < 0.6 else ("smooth" if mot < 2.5 else "dynamic")
    return round(sharp, 1), round(bright, 1), mlevel


def write_shotlist(
    segments: list[dict],
    analyses,
    fps: Fraction,
    srt_cues: list[dict],
    out_dir: Path,
    name: str,
    fmt_info: dict,
    summary: dict,
    outputs: dict,
) -> tuple[Path, Path]:
    """Generate `<name>_shotlist.json` and `<name>_shotlist.md`."""
    shots: list[dict] = []
    script_blocks: list[dict] = []
    off = 0.0

    for idx, seg in enumerate(segments, 1):
        ci = seg["clip_idx"]
        an = analyses[ci]
        clip = an.clip
        dur = seg["frames"] / float(fps)
        out_start = round(off, 3)
        out_end = round(off + dur, 3)
        src_start = round(seg["start"], 3)
        src_end = round(seg["start"] + dur, 3)
        off += dur

        seg_words = [
            w for w in an.words
            if w.get("status") == "keep" and src_start <= (w["start"] + w["end"]) / 2 < src_end
        ]
        transcript = " ".join((w.get("text") or "").strip() for w in seg_words if w.get("text")).strip()
        speakers: list[str] = []
        for w in seg_words:
            lbl = _format_speaker_label(w.get("speaker"))
            if lbl and lbl not in speakers:
                speakers.append(lbl)

        matched_cues = [
            c["index"] for c in srt_cues
            if ((c["start"] + c["end"]) / 2 >= out_start - 0.05
                and (c["start"] + c["end"]) / 2 <= out_end + 0.05)
        ]

        sharp, bright, mlevel = _window_stats(an.visual_stats, src_start, src_end)
        shot_id = f"S{idx:03d}"
        role = _suggest_role(an.kind, dur, mlevel, speakers)

        shot = {
            "shot_id": shot_id,
            "out_start": out_start,
            "out_end": out_end,
            "out_tc_start": _tc(out_start),
            "out_tc_end": _tc(out_end),
            "duration": round(dur, 3),
            "frames": seg["frames"],
            "src_file": clip.path.name,
            "src_path": str(clip.path),
            "src_start": src_start,
            "src_end": src_end,
            "src_fps": round(float(clip.fps), 3),
            "src_resolution": f"{clip.width}x{clip.height}",
            "kind": an.kind,
            "speakers": speakers,
            "transcript": transcript,
            "srt_cues": matched_cues,
            "visual": {
                "width": clip.width,
                "height": clip.height,
                "orientation": _orientation_label(clip.width, clip.height),
                "sharpness": sharp,
                "brightness": bright,
                "motion_level": mlevel,
                "has_audio": clip.has_audio,
            },
            "suggested_role": role,
            "notes": an.note or ("b-roll visual" if an.kind == "broll" else ""),
        }
        shots.append(shot)

        if an.kind == "speech" and transcript:
            main_spk = speakers[0] if len(speakers) == 1 else (", ".join(speakers) if speakers else None)
            if (script_blocks
                    and script_blocks[-1]["speaker"] == main_spk
                    and out_start - script_blocks[-1]["out_end"] <= 1.2):
                blk = script_blocks[-1]
                blk["out_end"] = out_end
                blk["shot_ids"].append(shot_id)
                for c_idx in matched_cues:
                    if c_idx not in blk["srt_cues"]:
                        blk["srt_cues"].append(c_idx)
                blk["text"] = (blk["text"] + " " + transcript).strip()
            else:
                script_blocks.append({
                    "block_id": f"B{len(script_blocks) + 1:03d}",
                    "speaker": main_spk,
                    "out_start": out_start,
                    "out_end": out_end,
                    "shot_ids": [shot_id],
                    "srt_cues": list(matched_cues),
                    "text": transcript,
                })

    data = {
        "schema_version": "2.0",
        "name": name,
        "roughcut_video": outputs.get("video"),
        "srt_file": outputs.get("srt"),
        "fcpxml_file": outputs.get("fcpxml"),
        "format": fmt_info,
        "summary": summary,
        "shots": shots,
        "script_blocks": script_blocks,
    }

    json_path = out_dir / f"{name}_shotlist.json"
    md_path = out_dir / f"{name}_shotlist.md"
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # Human & LLM-friendly Markdown shotlist
    L = [
        f"# Shotlist — {name}",
        "",
        f"- Video Roughcut: `{Path(outputs['video']).name}`" if outputs.get("video") else "- Video Roughcut: *(tidak dirender)*",
        f"- Subtitle SRT: `{Path(outputs['srt']).name}`" if outputs.get("srt") else "- Subtitle SRT: *(tidak ada)*",
        f"- Format: {fmt_info.get('width')}x{fmt_info.get('height')} @ {fmt_info.get('fps', 30):.3f}fps ({fmt_info.get('encoder', '')})",
        f"- Total Shot: {len(shots)} · Durasi Out: {summary.get('duration_out')}s",
        "",
        "## Daftar Shot",
        "",
        "| Shot | Timeline | Durasi | Tipe | Role | Pembicara | SRT | Sumber | Transkrip / Catatan Visual |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in shots:
        spk = ", ".join(s["speakers"]) or "-"
        cues = ", ".join(f"#{c}" for c in s["srt_cues"]) or "-"
        desc = s["transcript"] if s["transcript"] else f"[{s['visual']['motion_level']}, {s['visual']['orientation']}]"
        desc = desc.replace("|", "\\|").replace("\n", " ")[:180]
        src_ref = f"{s['src_file']} ({s['src_start']:.1f}–{s['src_end']:.1f}s)"
        L.append(
            f"| {s['shot_id']} | {s['out_tc_start']}–{s['out_tc_end']} | {s['duration']:.1f}s | "
            f"{s['kind']} | {s['suggested_role']} | {spk} | {cues} | {src_ref} | {desc} |"
        )

    if script_blocks:
        L += ["", "## Naskah / Transkrip Utuh (Berurutan)", ""]
        for b in script_blocks:
            spk_tag = f"**[{b['speaker']}]** " if b["speaker"] else ""
            shots_ref = ", ".join(b["shot_ids"])
            L.append(f"- `{_tc(b['out_start'])}–{_tc(b['out_end'])}` ({shots_ref}): {spk_tag}{b['text']}")

    md_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return json_path, md_path
