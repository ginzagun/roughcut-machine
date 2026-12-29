"""Orchestrates: collect -> dedup -> probe -> detect -> transcribe -> decide -> render/export -> shotlist + report."""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
import time
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path

from . import analyze as A
from . import curate as CU
from . import dedup as DD
from . import denoise as DN
from .export import write_fcpxml, write_srt_with_cues
from .probe import Clip, collect_inputs, probe, snap_fps
from .render import pick_encoder, render
from .shotlist import write_shotlist
from .transcribe import extract_wav, log, progress, resolve_engine, transcribe


def _cache_key(clip: Clip, engine: str, model: str | None, lang: str | None, diarize: bool = True) -> str:
    st = clip.path.stat()
    raw = f"{clip.path}|{st.st_size}|{st.st_mtime}|{engine}|{model}|{lang}|d={int(diarize)}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _fmt_bytes(b: int) -> str:
    if b >= 1024 ** 3:
        return f"{b / (1024 ** 3):.2f} GB"
    if b >= 1024 ** 2:
        return f"{b / (1024 ** 2):.1f} MB"
    if b >= 1024:
        return f"{b / 1024:.0f} KB"
    return f"{b} B"


class _Progress:
    """Monotonic, throttled progress reporter (0..1)."""

    def __init__(self):
        self.last, self.msg = -1.0, None

    def __call__(self, frac: float, msg: str = "") -> None:
        frac = max(self.last, min(1.0, frac))
        if frac - self.last < 0.005 and msg == self.msg and frac < 1.0:
            return
        self.last, self.msg = frac, msg
        progress(frac, msg)


def _transcribe_cached(clip: Clip, engine: str, model, lang, cache_dir: Path,
                       audio_src: Path | None = None, on_progress=None,
                       api_key: str | None = None, diarize: bool = True) -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cf = cache_dir / f"{_cache_key(clip, engine, model, lang, diarize=diarize)}{'_df' if audio_src else ''}.json"
    if cf.exists():
        return json.loads(cf.read_text())
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        extract_wav(audio_src or clip.path, wav)
        words = transcribe(
            wav, engine, model, lang, on_progress=on_progress,
            api_key=api_key, diarize=diarize, duration=clip.duration,
        )
    cf.write_text(json.dumps(words, ensure_ascii=False))
    return words


def target_dimensions(ref_w: int, ref_h: int, orientation: str = "source",
                      resolution: str | None = None) -> tuple[int, int]:
    """Compute even (width, height) from orientation ('source'|'horizontal'|'vertical'|'square')
    and resolution ('source'|'4k'|'1080p'|'720p'|legacy presets|'WxH')."""
    res = (resolution or "source").strip().lower()
    orient = (orientation or "source").strip().lower()

    # Custom WxH or explicit aspect preset passed in `resolution`
    if "x" in res:
        try:
            w, h = (int(x) for x in res.split("x", 1))
            if w > 0 and h > 0:
                return w - w % 2, h - h % 2
        except ValueError:
            pass
    legacy_presets = {
        "vertical": (1080, 1920), "9:16": (1080, 1920),
        "horizontal": (1920, 1080), "16:9": (1920, 1080),
        "square": (1080, 1080),
    }
    if res in legacy_presets:
        return legacy_presets[res]

    ref_w = max(2, int(ref_w))
    ref_h = max(2, int(ref_h))
    min_side = min(ref_w, ref_h)
    is_land = ref_w >= ref_h

    tiers = {"4k": (3840, 2160), "2160p": (3840, 2160),
             "1080p": (1920, 1080), "720p": (1280, 720)}
    if res in ("", "source"):
        if orient == "source":
            w, h = ref_w, ref_h
        elif orient == "horizontal":
            w, h = (ref_w, ref_h) if is_land else (round(min_side * 16 / 9), min_side)
        elif orient == "vertical":
            w, h = (ref_w, ref_h) if not is_land else (min_side, round(min_side * 16 / 9))
        elif orient == "square":
            w, h = min_side, min_side
        else:
            raise ValueError(f"Orientasi tidak dikenali: '{orientation}'")
    elif res in tiers:
        long_s, short_s = tiers[res]
        if orient == "source":
            w, h = (long_s, short_s) if is_land else (short_s, long_s)
        elif orient == "horizontal":
            w, h = long_s, short_s
        elif orient == "vertical":
            w, h = short_s, long_s
        elif orient == "square":
            w, h = short_s, short_s
        else:
            raise ValueError(f"Orientasi tidak dikenali: '{orientation}'")
    else:
        raise ValueError(f"Resolusi tidak dikenali: '{resolution}' (contoh: source, 4k, 1080p, 720p, vertical, 1080x1920)")

    return max(2, w - w % 2), max(2, h - h % 2)


def run(inputs: list[str], output_dir: str | None = None, name: str | None = None,
        engine: str = "auto", model: str | None = None, lang: str | None = "id",
        settings: A.Settings | None = None, render_video: bool = True, fcpxml: bool = True,
        srt: bool = True, resolution: str | None = None, fps: float | str | None = None,
        loudnorm: bool = False, sort: str = "time", fit: str = "pad", denoise: bool = False,
        transcriber=None, lite: bool = False, ai_curate: bool = False, curator=None,
        codec: str = "hevc", orientation: str = "source", shotlist: bool = True,
        diarize: bool = True, gemini_api_key: str | None = None) -> dict:
    """Main entry (Roughcut Machine v2). `transcriber(clip)->words` can be injected for tests."""
    t0 = time.time()
    s = settings or A.Settings()
    if lite:
        s = replace(s, remove_fillers=False, remove_retakes=False, remove_stutter=False, remove_blur=False,
                    sentence_aware=True, max_pause=max(s.max_pause, s.sentence_pause),
                    phrase_pause=max(s.phrase_pause, 1.8),
                    pad_before=max(s.pad_before, 0.15), pad_after=max(s.pad_after, 0.3))
        denoise, loudnorm = False, False
    P = _Progress()
    P(0.0, "Membaca file input")
    files = collect_inputs(inputs, sort=sort)
    if not files:
        raise RuntimeError("Tidak ada file video di input.")
    out_dir = (Path(output_dir).expanduser() if output_dir else files[0].parent / "roughcut").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or (Path(inputs[0]).expanduser().resolve().name if Path(inputs[0]).expanduser().is_dir()
                    else files[0].stem)
    eng = "custom" if transcriber else resolve_engine(engine)
    log(f"{len(files)} klip, engine={eng}, codec={codec}, output={out_dir}")

    vlm = None
    if ai_curate and curator is None:
        model_dir = CU.find_model()
        if not model_dir:
            raise RuntimeError("Kurasi AI butuh model MiniCPM-V di ~/models/MiniCPM-V-4.7-REAP-19B "
                               "(atau set ROUGHCUT_VLM_MODEL).")
        vlm = CU.OptiqVLM(model_dir, log=log)

        def curator(clip, skip, on_progress):
            stats = curator.stats = {"frames": 0, "unparsed": 0}
            logf = out_dir / ".cache" / f"ai_{clip.path.stem}.jsonl"
            logf.parent.mkdir(parents=True, exist_ok=True)
            with logf.open("w", encoding="utf-8") as fh:
                def on_verdict(t, score, why):
                    stats["frames"] += 1
                    stats["unparsed"] += score is None
                    log(f"  AI {t:5.1f}s: " + (f"{score} {why}" if score is not None else "?? (tidak terbaca)"))
                    fh.write(json.dumps({"t": t, "score": score, "reason": why, "raw": vlm.last_raw},
                                        ensure_ascii=False) + "\n")
                return CU.curate_clip(clip, vlm.judge, skip=skip, on_progress=on_progress,
                                      on_verdict=on_verdict)
    try:
        return _run(inputs, files, out_dir, name, eng, model, lang, s, render_video, fcpxml, srt,
                    resolution, fps, loudnorm, fit, denoise, transcriber, lite, ai_curate, curator, vlm,
                    P, t0, codec, orientation, shotlist, diarize, gemini_api_key)
    finally:
        if vlm:
            vlm.stop()


def _run(inputs, files, out_dir, name, eng, model, lang, s, render_video, fcpxml, srt,
         resolution, fps, loudnorm, fit, denoise, transcriber, lite, ai_curate, curator, vlm,
         P, t0, codec, orientation, shotlist, diarize, gemini_api_key):
    if denoise and not DN.available():
        raise RuntimeError("--denoise butuh DeepFilterNet (binary `deep-filter` atau `pip install deepfilternet`).")

    total_input_bytes = sum(f.stat().st_size for f in files if f.exists())
    duplicates: list[DD.SkippedDuplicate] = []
    if s.dedup and len(files) > 1:
        P(0.01, "Mengecek file duplikat")
        files, exact_dups = DD.dedup_exact(files)
        for d in exact_dups:
            log(f"Duplikat persis dibuang: {d.path.name} (sama dengan {d.duplicate_of.name})")
        duplicates.extend(exact_dups)

    clips = [probe(f) for f in files]
    if s.dedup and s.dedup_visual and len(clips) > 1:
        P(0.02, "Mengecek duplikat visual")
        clips, vis_dups = DD.dedup_visual(clips)
        for d in vis_dups:
            log(f"Duplikat visual dibuang: {d.path.name} (sama dengan {d.duplicate_of.name})")
        duplicates.extend(vis_dups)
    files = [c.path for c in clips]

    analyses: list[A.ClipAnalysis] = []
    clean_audio: dict[int, Path] = {}
    ana_end = 0.65 if render_video else 0.95
    total_dur = sum(max(0.1, c.duration) for c in clips)
    done_dur = 0.0
    model_announced = False
    for i, (f, clip) in enumerate(zip(files, clips), 1):
        base = 0.03 + (ana_end - 0.03) * done_dur / total_dur
        span = (ana_end - 0.03) * max(0.1, clip.duration) / total_dur
        done_dur += max(0.1, clip.duration)
        an = A.ClipAnalysis(clip=clip)
        analyses.append(an)
        log(f"[{i}/{len(files)}] {f.name} ({clip.duration:.1f}s)")
        P(base, f"Analisis klip {i}/{len(files)}: {f.name}")
        if clip.duration < s.min_clip or not clip.has_video:
            an.kind, an.note = "dropped", ("klip terlalu pendek" if clip.has_video else "tidak ada video")
            continue
        if denoise and clip.has_audio:
            P(base, f"Bersihkan noise {i}/{len(files)}: {f.name}")
            clean_audio[i - 1] = DN.denoise_clip(clip.path, out_dir / ".cache")
        if eng != "stockshot" or s.remove_black:
            an.silences, an.blacks = A.detect_silence_black(
                clip, s, clean_audio.get(i - 1), skip_audio=(eng == "stockshot")
            )
        will_asr = not transcriber and eng not in ("silence", "stockshot") and clip.has_audio
        if eng == "stockshot":
            P(base + 0.2 * span, f"Analisis visual stokshot {i}/{len(files)}: {f.name}")
        else:
            P(base + 0.2 * span, f"{'Transkrip' if will_asr else 'Deteksi bicara'} klip {i}/{len(files)}: {f.name}")

        looks_broll = False
        if lite and clip.has_audio and eng != "stockshot":
            pre = A.silence_speech_regions(an, s)
            if eng == "gemini":
                looks_broll = not pre
            else:
                looks_broll = not pre or (len(pre) == 1 and pre[0]["end"] - pre[0]["start"] > 0.95 * clip.duration)
        if eng == "stockshot" or looks_broll:
            words = None
        elif transcriber:
            words = transcriber(clip)
        elif eng == "silence" or not clip.has_audio:
            words = None
        else:
            if not model_announced:
                log(f"Memuat engine transkrip ({eng})…")
                model_announced = True
            tmsg = f"Transkrip klip {i}/{len(files)}: {f.name}"
            words = _transcribe_cached(
                clip, eng, model, lang, out_dir / ".cache", clean_audio.get(i - 1),
                on_progress=lambda x, b=base, sp=span, m=tmsg: P(b + sp * (0.2 + 0.70 * x), m),
                api_key=gemini_api_key, diarize=diarize)

        if eng == "stockshot":
            an.words = []
        elif words is None:
            an.words = A.silence_speech_regions(an, s) if clip.has_audio else []
            speech_time = sum(w["end"] - w["start"] for w in an.words)
            if not an.words or (len(an.words) == 1 and speech_time > 0.95 * clip.duration):
                an.words = []
        else:
            an.words = [dict(w, status="keep") for w in words]
            A.refine_words(an.words, an.silences)
            A.mark_fillers(an.words, s)
            if lite and any(w["status"] == "keep" for w in an.words):
                n_fill = A.fill_uncovered_speech(an, s)
                if n_fill:
                    an.note = f"{n_fill} bagian suara tak terbaca tetap dipertahankan"

        is_broll = eng == "stockshot" or not any(w["status"] == "keep" for w in an.words)
        if is_broll:
            an.kind = "broll"
            if s.broll == "drop":
                an.kind, an.note = "dropped", "b-roll (dibuang sesuai setting)"
            elif s.remove_blur or s.remove_shaky or s.remove_unpurpose:
                P(base + 0.5 * span, f"Cek goyang/blur/unpurpose b-roll {i}/{len(files)}: {f.name}")
                bad = A.detect_bad_footage(clip, s)
                an.blurs = bad["blur"] if s.remove_blur else []
                an.shakes = bad["shaky"] if s.remove_shaky else []
                if s.remove_unpurpose:
                    an.overexposed = bad["overexposed"]
                    an.dark = bad["dark"]
                    an.finger_covered = bad["finger_covered"]
                    an.flat_empty = bad["flat_empty"]
                an.visual_stats = bad.get("stats", {})
            if ai_curate and an.kind == "broll":
                if vlm and vlm.proc is None:
                    P(base + 0.6 * span, "Memuat model AI (MiniCPM-V)…")
                    vlm.start()
                cmsg = f"Kurasi AI b-roll {i}/{len(files)}: {f.name}"
                P(base + 0.6 * span, cmsg)
                an.ai_rejects = curator(
                    clip, an.shakes + an.blacks,
                    lambda x, b=base, sp=span, m=cmsg: P(b + sp * (0.6 + 0.4 * x), m))
                st = getattr(curator, "stats", None)
                if st and st["frames"] and st["unparsed"] * 2 > st["frames"]:
                    an.note = f"AI tidak menjawab {st['unparsed']}/{st['frames']} frame"
                    log(f"⚠ {an.note} — lihat {out_dir / '.cache'}/ai_{clip.path.stem}.jsonl")
        elif s.remove_unpurpose:
            P(base + 0.75 * span, f"Cek shot gagal klip {i}/{len(files)}: {f.name}")
            bad = A.detect_bad_footage(clip, replace(s, remove_shaky=False))
            an.overexposed = bad["overexposed"]
            an.dark = bad["dark"]
            an.finger_covered = bad["finger_covered"]
            an.visual_stats = bad.get("stats", {})
        P(base + span, f"Analisis klip {i}/{len(files)}: {f.name}")

    P(ana_end, "Menyusun potongan")
    retakes = A.mark_retakes([a for a in analyses], s) if eng not in ("silence", "stockshot") else []

    for an in analyses:
        if an.kind != "dropped":
            A.finalize_keep(an, s, engine=eng)

    live = [a for a in analyses if a.kind != "dropped"]
    if not live:
        raise RuntimeError("Semua klip terbuang — cek setting / input.")
    ref = next((a.clip for a in live if a.kind == "speech"), live[0].clip)
    W, H = target_dimensions(ref.width, ref.height, orientation=orientation, resolution=resolution)
    FPS = snap_fps(Fraction(str(fps))) if fps else ref.fps

    segments = []
    for ci, an in enumerate(analyses):
        if an.kind == "dropped":
            continue
        has_asr_words = any(w["status"] == "keep" and w.get("text") for w in an.words)
        if eng == "stockshot":
            min_seg = max(s.broll_orphan, s.min_segment)
        elif an.kind == "speech" and has_asr_words:
            min_seg = min(s.min_segment, 0.15)
        else:
            min_seg = s.min_segment
        for a, b in an.keep:
            sf = round(a * FPS)
            n = int((b - sf / FPS) * FPS)
            max_n = int((an.clip.duration - sf / FPS) * FPS)
            n = min(n, max_n)
            if n < max(1, int(min_seg * FPS)):
                continue
            segments.append({"clip_idx": ci, "src": an.clip.path, "has_audio": an.clip.has_audio,
                             "audio_src": clean_audio.get(ci),
                             "start_f": sf, "start": sf / float(FPS), "frames": n})
    if not segments:
        raise RuntimeError("Semua segmen terbuang — cek setting / input.")

    dup_dur = 0.0
    for d in duplicates:
        try:
            dup_dur += probe(d.path).duration
        except Exception:
            pass
    total_in = sum(a.clip.duration for a in analyses) + dup_dur
    total_out = sum(sg["frames"] for sg in segments) / float(FPS)
    outputs: dict[str, str] = {}
    used_enc = pick_encoder(codec) if render_video else codec

    P(ana_end, "Menulis timeline, subtitle & shotlist")
    if fcpxml:
        outputs["fcpxml"] = str(write_fcpxml(segments, [a.clip for a in analyses],
                                             out_dir / f"{name}_roughcut.fcpxml", f"{name} roughcut", W, H, FPS))
    srt_cues: list[dict] = []
    if srt and eng != "stockshot":
        p, srt_cues = write_srt_with_cues(segments, analyses, FPS, out_dir / f"{name}_roughcut.srt")
        if p:
            outputs["srt"] = str(p)

    bytes_out = 0
    if render_video:
        mp4_path = render(
            segments, out_dir / f"{name}_roughcut.mp4", W, H, FPS, loudnorm=loudnorm, fit=fit,
            codec=codec, on_progress=lambda x, m: P(ana_end + (0.99 - ana_end) * x, m))
        outputs["video"] = str(mp4_path)
        bytes_out = mp4_path.stat().st_size if mp4_path.exists() else 0

    bytes_saved_pct = round(100 * (1 - bytes_out / total_input_bytes), 1) if (total_input_bytes and bytes_out) else 0.0
    saved_pct = round(100 * (1 - total_out / total_in), 1) if total_in else 0.0
    fmt_info = {"width": W, "height": H, "fps": float(FPS), "encoder": used_enc, "orientation": orientation}

    if shotlist:
        sl_json, sl_md = write_shotlist(
            segments, analyses, FPS, srt_cues, out_dir, name, fmt_info,
            summary={
                "duration_in": round(total_in, 2),
                "duration_out": round(total_out, 2),
                "saved_pct": saved_pct,
                "bytes_in": total_input_bytes,
                "bytes_out": bytes_out,
                "bytes_saved_pct": bytes_saved_pct,
                "duplicates_removed": len(duplicates),
            },
            outputs=outputs,
        )
        outputs["shotlist_json"] = str(sl_json)
        outputs["shotlist_md"] = str(sl_md)

    report = {
        "version": "2.1.0",
        "name": name, "mode": "ringan" if lite else "lengkap", "engine": eng,
        "format": fmt_info,
        "duration_in": round(total_in, 2), "duration_out": round(total_out, 2),
        "saved_pct": saved_pct,
        "bytes_in": total_input_bytes, "bytes_out": bytes_out, "bytes_saved_pct": bytes_saved_pct,
        "duplicates_removed": len(duplicates),
        "duplicates": [{"file": d.path.name, "duplicate_of": d.duplicate_of.name, "kind": d.kind, "bytes": d.bytes}
                       for d in duplicates],
        "segments": len(segments), "outputs": outputs, "retakes": retakes,
        "settings": asdict(s), "elapsed_s": round(time.time() - t0, 1),
        "clips": [],
    }
    for an in analyses:
        kept = sum(b - a for a, b in an.keep)
        rem = {}
        for w in an.words:
            if w["status"] != "keep":
                rem.setdefault(w["status"], []).append(w["text"])
        report["clips"].append({
            "file": an.clip.path.name, "kind": an.kind, "note": an.note,
            "duration": round(an.clip.duration, 2), "kept": round(kept, 2),
            "removed_words": {k: v for k, v in rem.items()},
            "black": an.blacks, "blur": an.blurs, "shaky": an.shakes,
            "overexposed": an.overexposed, "dark": an.dark,
            "finger_covered": an.finger_covered, "flat_empty": an.flat_empty,
            "ai": [{"start": a, "end": b, "reason": w} for a, b, w in an.ai_rejects],
            "cuts": _cuts(an) if an.kind == "speech" else [],
        })
    md_path = out_dir / f"{name}_report.md"
    outputs["report"] = str(md_path)
    (out_dir / f"{name}_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    md_path.write_text(_report_md(report), encoding="utf-8")
    P(1.0, "Selesai")
    msg_sz = f", ukuran {_fmt_bytes(total_input_bytes)} -> {_fmt_bytes(bytes_out)} (hemat {bytes_saved_pct}%)" if bytes_out else ""
    log(f"Selesai: {total_in:.1f}s -> {total_out:.1f}s (hemat {saved_pct}%){msg_sz} dalam {report['elapsed_s']}s")
    return report


_END = re.compile(r"[.?!…]['\")]*$")


def _cuts(an) -> list[dict]:
    """Per kept segment: time range + spoken text; flag where a cut lands inside a sentence."""
    out = []
    prev_end_ok = True
    n = len(an.keep)
    for i, (a, b) in enumerate(an.keep):
        ws = [w for w in an.words if w.get("status") == "keep" and a <= (w["start"] + w["end"]) / 2 <= b]
        text = " ".join((w["text"].strip() or "[suara tak terbaca]") for w in ws).strip()
        end_ok = bool(ws) and bool(_END.search(ws[-1]["text"].strip()))
        out.append({"start": round(a, 2), "end": round(b, 2), "text": text,
                    "mid_start": (i > 0 and not prev_end_ok),
                    "mid_end": (i < n - 1 and not end_ok)})
        prev_end_ok = end_ok
    return out


def _fmt(t: float) -> str:
    m, s = divmod(int(round(t)), 60)
    return f"{m}:{s:02d}"


def _fmt_ms(t: float) -> str:
    m, sec = divmod(t, 60)
    return f"{int(m)}:{sec:04.1f}"


def _report_md(r: dict) -> str:
    L = [f"# Roughcut v2 — {r['name']}", "",
         f"- Durasi: **{_fmt(r['duration_in'])} → {_fmt(r['duration_out'])}** (hemat {r['saved_pct']}%)"]
    if r.get("bytes_out"):
        L.append(f"- Ukuran Storage: **{_fmt_bytes(r['bytes_in'])} → {_fmt_bytes(r['bytes_out'])}** (hemat {r['bytes_saved_pct']}%)")
    L += [
        f"- Segmen: {r['segments']} · Format: {r['format']['width']}x{r['format']['height']} @ {r['format']['fps']:.3f}fps · Codec: {r['format'].get('encoder', '')}",
        f"- Mode: {r['mode']} · Engine: {r['engine']} · Duplikat dibuang: {r.get('duplicates_removed', 0)} · Waktu proses: {r['elapsed_s']}s",
        "",
    ]
    if r.get("duplicates"):
        L += ["## File duplikat dibuang", ""]
        for d in r["duplicates"]:
            L.append(f"- `{d['file']}` ({d['kind']}, {_fmt_bytes(d['bytes'])}) — duplikat dari `{d['duplicate_of']}`")
        L.append("")
    L += ["## Per klip", ""]
    for c in r["clips"]:
        L.append(f"**{c['file']}** — {c['kind']}, {_fmt(c['duration'])} → {_fmt(c['kept'])}"
                 + (f" ({c['note']})" if c["note"] else ""))
        for k, v in c["removed_words"].items():
            L.append(f"- {k}: {', '.join(x for x in v if x)[:300] or len(v)}")
        if c["black"]:
            L.append(f"- layar hitam dibuang: {len(c['black'])} bagian")
        if c["blur"]:
            L.append(f"- blur dibuang: {len(c['blur'])} bagian")
        for key, label in (("overexposed", "terlalu silau (overexposed)"),
                           ("dark", "terlalu gelap/tertutup"),
                           ("finger_covered", "lensa tertutup jari"),
                           ("flat_empty", "shot polos tanpa objek")):
            if c.get(key):
                L.append(f"- {label} dibuang: " + ", ".join(f"{_fmt(a)}–{_fmt(b)}" for a, b in c[key]))
        for x in c.get("ai", []):
            L.append(f"- AI buang {_fmt(x['start'])}–{_fmt(x['end'])}: {x['reason'] or 'tidak layak'}")
        if c["shaky"]:
            L.append("- goyang/diayun dibuang: " + ", ".join(f"{_fmt(a)}–{_fmt(b)}" for a, b in c["shaky"]))
        cuts = c.get("cuts") or []
        if cuts:
            nmid = sum(1 for x in cuts if x["mid_end"])
            L.append(f"- potongan: {len(cuts)} · memotong di tengah kalimat: {nmid}")
            for x in cuts:
                mark = "⚠" if x["mid_end"] else " "
                L.append(f"  {mark} {_fmt_ms(x['start'])}–{_fmt_ms(x['end'])} ({x['end'] - x['start']:.1f}s) {x['text'][:160]}")
        L.append("")
    if r["retakes"]:
        L += ["## Retake terdeteksi (take awal dibuang)", ""]
        for x in r["retakes"]:
            L.append(f"- ✂ \"{x['dropped']}\"  →  ✓ \"{x['kept']}\"  ({x['score']})")
    return "\n".join(L) + "\n"
