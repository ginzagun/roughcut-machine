"""Decide what to keep: pauses, fillers, retakes, black/blurry frames, junk clips."""
from __future__ import annotations

import platform
import re
import subprocess
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from .probe import Clip

# ---------------------------------------------------------------- settings


@dataclass
class Settings:
    max_pause: float = 0.45        # pauses longer than this get cut
    sentence_aware: bool = False   # lite mode: cut only between sentences / at long pauses
    sentence_pause: float = 0.6    # (sentence_aware) gap after . ? ! longer than this is cut
    phrase_pause: float = 1.2      # (sentence_aware) gap inside a sentence is cut only above this
    pad_before: float = 0.10       # breathing room before speech
    pad_after: float = 0.18        # breathing room after speech
    min_segment: float = 0.30      # drop kept pieces shorter than this
    min_clip: float = 0.8          # clips shorter than this are accidental taps
    silence_db: float = -35.0      # silencedetect threshold
    remove_fillers: bool = True
    remove_retakes: bool = True
    remove_stutter: bool = False   # "saya saya" -> "saya" (off: Indonesian reduplication)
    retake_lookahead: int = 4      # phrases to look ahead for a retake
    retake_window: float = 45.0    # seconds
    retake_threshold: float = 0.75
    broll: str = "keep"            # keep | drop  (clips with no speech)
    broll_trim: float = 0.3        # trim shaky head/tail of b-roll
    broll_max: float | None = None # cap b-roll length (seconds)
    remove_black: bool = True
    remove_blur: bool = True       # only applied to b-roll
    remove_shaky: bool = True      # b-roll: cut whip pans / handheld shake (camera-motion based)
    shake_jitter: float = 2.0      # erratic motion, % of frame per 0.1 s
    shake_motion: float = 5.0      # overall camera motion, % of frame per 0.1 s
    shake_min_len: float = 3.0     # only sustained chaos is cut; 1-2 s whips (following a subject) stay
    settle_jitter: float = 1.5     # after a swing, keep cutting until the camera has settled
    settle_motion: float = 2.5     # (both below these) — the wobbly "landing" is junk too
    broll_orphan: float = 2.5      # b-roll leftover shorter than this, touching a shaky/AI cut, goes too
    broll_tail_orphan: float = 5.0  # leftover after a junk cut up to the clip's end (before pressing stop)
    dedup: bool = True             # skip exact & visual duplicate clips
    dedup_visual: bool = True
    remove_unpurpose: bool = True  # cut overexposed, dark, finger-over-lens, flat empty shots


# ---------------------------------------------------------------- ffmpeg detectors


def detect_silence_black(
    clip: Clip, s: Settings, audio_src: Path | None = None, skip_audio: bool = False
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """One decode pass: silencedetect on audio (denoised if given), blackdetect on video."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats"]
    if platform.system() == "Darwin":
        cmd += ["-hwaccel", "videotoolbox"]
    cmd += ["-i", str(clip.path)]
    if audio_src and not skip_audio:
        cmd += ["-i", str(audio_src)]
    if clip.has_audio and not skip_audio:
        if audio_src:
            cmd += ["-map", "1:a"]
        cmd += ["-af", f"silencedetect=noise={s.silence_db}dB:d=0.25"]
    else:
        cmd += ["-an"]
    if clip.has_video and s.remove_black:
        if audio_src and not skip_audio:
            cmd += ["-map", "0:v"]
        cmd += ["-vf", "blackdetect=d=0.4:pix_th=0.10"]
    else:
        cmd += ["-vn"]
    cmd += ["-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True).stderr

    silences, cur = [], None
    if not skip_audio:
        for m in re.finditer(r"silence_(start|end): (-?[\d.]+)", err):
            t = max(0.0, float(m.group(2)))
            if m.group(1) == "start":
                cur = t
            elif cur is not None:
                silences.append((cur, t))
                cur = None
        if cur is not None:
            silences.append((cur, clip.duration))
        if not clip.has_audio:
            silences = [(0.0, clip.duration)]

    blacks = [(float(a), float(b)) for a, b in
              re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", err)]
    return silences, blacks


def _bad_runs(times: list[float], bad: list[bool], win: float, dur: float,
              min_len: float, fill_gap: float, unsettled: list[bool] | None = None
              ) -> list[tuple[float, float]]:
    """Window flags -> merged intervals; tiny good islands between bad runs are swallowed.

    With `unsettled`, a run that qualifies is widened over the neighbouring windows that are
    still unsettled (camera wobbling into/out of the swing). Length is judged on the core only."""
    iv = merge([(t, min(dur, t + win)) for t, b in zip(times, bad) if b], gap=fill_gap)
    iv = [(a, b) for a, b in iv if b - a >= min_len]
    if unsettled:
        out = []
        for a, b in iv:
            k = next(i for i, t in enumerate(times) if t >= a - 1e-6)
            while k > 0 and unsettled[k - 1]:
                k -= 1
            a = times[k]
            j = max(i for i, t in enumerate(times) if t < b - 1e-6)
            while j + 1 < len(times) and unsettled[j + 1]:
                j += 1
            out.append((a, min(dur, times[j] + win)))
        iv = merge(out)
    return iv


def _tail_swing_onset(delta: list[float], fps: float) -> int | None:
    span = round(fps)
    if len(delta) < 2 * span or span < 2:
        return None
    split = len(delta) - span
    first = max(span, split - span)
    for start in range(first, len(delta) - 1):
        anchor = min(start, split)
        prior = sorted(delta[anchor - span:anchor])
        baseline = prior[span // 2]
        tail = delta[start:]
        if start < split:
            strong = any(d >= 30.0 for d in tail[:5])
            sustained = all(d >= max(1.8 * baseline, 17.0) for d in tail[:3])
            if not strong or not sustained or any(d < 12.0 for d in tail):
                continue
        else:
            threshold = max(2.1 * baseline, 17.0)
            if min(tail[0], tail[1]) < threshold or max(tail[0], tail[1]) < 24.0:
                continue
        onset = start
        while onset > first and delta[onset - 1] > max(baseline * 1.4, 9.0):
            onset -= 1
        return onset
    return None


def stop_swing(delta: list[float], fps: float, duration: float) -> tuple[float, float] | None:
    onset = _tail_swing_onset(delta, fps)
    if onset is None:
        return None
    return (max(0.0, (onset - 0.5) / fps), duration)


def start_swing(delta: list[float], fps: float, duration: float) -> tuple[float, float] | None:
    onset = _tail_swing_onset(list(reversed(delta)), fps)
    if onset is None:
        return None
    return (0.0, min(duration, (len(delta) - onset + 0.5) / fps))


def detect_bad_footage(clip: Clip, s: Settings, fps: int = 10, width: int = 216) -> dict:
    """One low-res decode pass over a clip: camera shake/whip (optical flow) + blur + unpurpose.

    Shaky = camera swung around: fast AND erratic motion sustained for >= shake_min_len seconds
    (pointing at the sky/ground, finger on the lens). A subject passing close, or a pan following
    it, also moves the image fast, but only for a second or two, so short bursts are kept. Values
    are % of the frame per 1/fps s, averaged over 1 s windows stepped every 0.5 s.
    """
    empty = {
        "shaky": [], "blur": [], "overexposed": [], "dark": [],
        "finger_covered": [], "flat_empty": [], "stats": {},
    }
    try:
        import cv2
        import numpy as np
    except ImportError:
        return empty
    W = width - width % 2
    H = max(2, int(round(W * clip.height / max(1, clip.width) / 2)) * 2)
    cmd = ["ffmpeg", "-v", "error", "-i", str(clip.path), "-an", "-sn",
           "-vf", f"fps={fps},scale={W}:{H},format=rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    fs = W * H * 3
    rows, prev = [], None   # (t, dx%, dy%, sharp, mean_y, std_y, pct_blown, mean_r, mean_g, mean_b, edge_ratio)
    swing_step = max(1, round(fps / 6))
    swing_fps = fps / swing_step
    delta: list[float] = []
    prev_swing_y = None
    i = 0
    while True:
        buf = proc.stdout.read(fs)
        if len(buf) < fs:
            break
        rgb = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gf = g.astype(np.float32)
        if s.remove_shaky and i % swing_step == 0:
            if prev_swing_y is not None:
                delta.append(float(np.abs(gf - prev_swing_y).mean()))
            prev_swing_y = gf.copy()
        mean_y = float(gf.mean())
        std_y = float(gf.std())
        pct_blown = float((g >= 245).mean())
        mean_r, mean_g, mean_b = (float(rgb[:, :, k].mean()) for k in range(3))
        sharp = float(cv2.Laplacian(g, cv2.CV_64F).var()) if mean_y > 20 else None
        gx = np.abs(gf[1:-1, 2:] - gf[1:-1, :-2])
        gy = np.abs(gf[2:, 1:-1] - gf[:-2, 1:-1])
        edge_ratio = float(((gx + gy) >= 28.0).mean())
        dx = dy = 0.0
        if prev is not None and s.remove_shaky:
            pts = cv2.goodFeaturesToTrack(prev, 200, 0.01, 6)
            if pts is not None and len(pts) >= 8:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None)
                a, b = pts[st == 1], nxt[st == 1]
                if len(a) >= 8:
                    M, _ = cv2.estimateAffinePartial2D(a, b)
                    if M is not None:
                        dx, dy = float(M[0, 2]) / W * 100, float(M[1, 2]) / H * 100
        rows.append((i / fps, dx, dy, sharp, mean_y, std_y, pct_blown, mean_r, mean_g, mean_b, edge_ratio))
        prev = g
        i += 1
    proc.stdout.close()
    proc.wait()
    if len(rows) < fps * 2:
        return empty

    t = np.array([r[0] for r in rows])
    d = np.array([[r[1], r[2]] for r in rows])
    times, shaky_flags, unsettled, blur_flags = [], [], [], []
    overexp_flags, dark_flags, finger_flags, flat_flags = [], [], [], []
    win_stats = []
    sharp_vals = [r[3] for r in rows if r[3] is not None]
    med = float(np.median(sharp_vals)) if sharp_vals else 0.0
    step = 0.5
    w0 = 0.0
    while w0 < clip.duration - 0.25:
        m = (t >= w0) & (t < w0 + 1.0)
        if m.sum() >= max(2, fps // 3):
            idx_m = np.nonzero(m)[0]
            v = d[m]
            motion = float(np.hypot(v[:, 0], v[:, 1]).mean())
            jitter = float(np.hypot(*(v - v.mean(axis=0)).T).mean())
            times.append(w0)
            shaky_flags.append(jitter >= s.shake_jitter and motion >= s.shake_motion)
            unsettled.append(jitter >= s.settle_jitter or motion >= s.settle_motion)

            sh = [rows[k][3] for k in idx_m if rows[k][3] is not None]
            win_sharp = float(np.mean(sh)) if sh else None
            win_y = float(np.mean([rows[k][4] for k in idx_m]))
            win_std = float(np.mean([rows[k][5] for k in idx_m]))
            win_blown = float(np.mean([rows[k][6] for k in idx_m]))
            win_r = float(np.mean([rows[k][7] for k in idx_m]))
            win_g = float(np.mean([rows[k][8] for k in idx_m]))
            win_b = float(np.mean([rows[k][9] for k in idx_m]))
            win_edge = float(np.mean([rows[k][10] for k in idx_m]))

            is_blur = bool(win_sharp is not None and (
                (med > 0 and win_sharp < 0.35 * med) or (win_sharp < 12.0 and win_std >= 10.0)
            ))
            is_over = win_y > 238.0 and win_blown > 0.70
            is_dark = win_y < 14.0 and win_std < 12.0
            is_finger = (win_edge < 0.015 and win_r > 1.25 * win_g
                         and win_r > 1.35 * win_b and win_y < 180.0)
            is_flat = (win_edge < 0.012 and win_std < 14.0
                       and win_sharp is not None and win_sharp < 18.0
                       and not is_over and not is_dark and not is_finger)

            blur_flags.append(is_blur)
            overexp_flags.append(is_over)
            dark_flags.append(is_dark)
            finger_flags.append(is_finger)
            flat_flags.append(is_flat)
            win_stats.append({
                "t0": round(w0, 2), "t1": round(min(clip.duration, w0 + 1.0), 2),
                "motion": round(motion, 2), "brightness": round(win_y, 1),
                "sharpness": round(win_sharp, 1) if win_sharp is not None else 0.0,
            })
        w0 += step

    avg_motion = float(np.mean([w["motion"] for w in win_stats])) if win_stats else 0.0
    motion_level = "static" if avg_motion < 0.6 else ("smooth" if avg_motion < 2.5 else "dynamic")
    shaky_cuts = _bad_runs(times, shaky_flags, 1.0, clip.duration, s.shake_min_len, 1.0, unsettled)
    if s.remove_shaky and delta:
        head_sw = start_swing(delta, swing_fps, clip.duration)
        tail_sw = stop_swing(delta, swing_fps, clip.duration)
        if head_sw:
            shaky_cuts.append(head_sw)
        if tail_sw:
            shaky_cuts.append(tail_sw)
        shaky_cuts = merge(shaky_cuts)
    return {
        "shaky": shaky_cuts,
        "blur": _bad_runs(times, blur_flags, 1.0, clip.duration, 1.0, 0.5),
        "overexposed": _bad_runs(times, overexp_flags, 1.0, clip.duration, 1.0, 0.5),
        "dark": _bad_runs(times, dark_flags, 1.0, clip.duration, 1.0, 0.5),
        "finger_covered": _bad_runs(times, finger_flags, 1.0, clip.duration, 1.5, 0.5),
        "flat_empty": _bad_runs(times, flat_flags, 1.0, clip.duration, 2.5, 0.5),
        "stats": {
            "avg_sharpness": round(float(np.mean(sharp_vals)), 1) if sharp_vals else 0.0,
            "avg_brightness": round(float(np.mean([r[4] for r in rows])), 1),
            "avg_motion": round(avg_motion, 2),
            "motion_level": motion_level,
            "windows": win_stats,
        },
    }


# ---------------------------------------------------------------- text helpers

_SENT_END = re.compile(r"[.!?…]['\"”)]*$")
_FILLER_RE = re.compile(r"^(e+h*m*|e+m+|a+h*|a{2,}|u+h*m*|u+m+|h+m+|m{2,}|hm+|uh+|eh+|ehm+|anu)$")


def norm(t: str) -> str:
    return re.sub(r"[^\w\s-]", "", t.lower()).strip()


def is_filler(t: str) -> bool:
    n = norm(t).replace("-", "")
    return bool(n) and bool(_FILLER_RE.match(n))


# ---------------------------------------------------------------- interval helpers


def merge(iv: list[tuple[float, float]], gap: float = 0.0) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def subtract(keep: list[tuple[float, float]], cut: list[tuple[float, float]]) -> list[tuple[float, float]]:
    res = []
    for a, b in keep:
        pieces = [(a, b)]
        for c, d in cut:
            nxt = []
            for x, y in pieces:
                if d <= x or c >= y:
                    nxt.append((x, y))
                    continue
                if c > x:
                    nxt.append((x, c))
                if d < y:
                    nxt.append((d, y))
            pieces = nxt
        res += pieces
    return res


# ---------------------------------------------------------------- core analysis


@dataclass
class ClipAnalysis:
    clip: Clip
    kind: str = "speech"  # speech | broll | dropped
    words: list[dict] = field(default_factory=list)   # all words with "status"
    keep: list[tuple[float, float]] = field(default_factory=list)
    silences: list[tuple[float, float]] = field(default_factory=list)
    blacks: list[tuple[float, float]] = field(default_factory=list)
    blurs: list[tuple[float, float]] = field(default_factory=list)
    shakes: list[tuple[float, float]] = field(default_factory=list)
    overexposed: list[tuple[float, float]] = field(default_factory=list)
    dark: list[tuple[float, float]] = field(default_factory=list)
    finger_covered: list[tuple[float, float]] = field(default_factory=list)
    flat_empty: list[tuple[float, float]] = field(default_factory=list)
    ai_rejects: list[tuple[float, float, str]] = field(default_factory=list)  # (start, end, reason)
    visual_stats: dict = field(default_factory=dict)
    note: str = ""


def refine_words(words: list[dict], silences: list[tuple[float, float]]) -> None:
    """Trim word timestamps that bleed into silence; flag hallucinations inside long silence."""
    for w in words:
        ws, we = w["start"], w["end"]
        for s, e in silences:
            if e <= ws or s >= we:
                continue
            if s <= ws and e >= we:
                if e - s >= 0.8:
                    w["status"] = "hallucination"
                break
            if s <= ws < e < we:
                ws = e
            elif ws < s < we <= e:
                we = s
            elif ws < s and e < we:
                if s - ws >= we - e:
                    we = s
                else:
                    ws = e
        if we - ws >= 0.04:
            w["start"], w["end"] = ws, we


def mark_fillers(words: list[dict], s: Settings) -> None:
    if not s.remove_fillers:
        return
    for w in words:
        if w["status"] == "keep" and is_filler(w["text"]):
            w["status"] = "filler"
    if s.remove_stutter:
        live = [w for w in words if w["status"] == "keep"]
        for a, b in zip(live, live[1:]):
            na = norm(a["text"])
            if len(na) >= 2 and na == norm(b["text"]) and b["start"] - a["end"] < 0.4:
                a["status"] = "stutter"


def build_phrases(analyses: list[ClipAnalysis], gap: float = 0.6) -> list[dict]:
    phrases = []
    offset = 0.0
    for ci, an in enumerate(analyses):
        if an.kind == "dropped":
            continue
        cur = None
        for w in an.words:
            if w["status"] != "keep":
                continue
            new = (cur is None or w["start"] - cur["words"][-1]["end"] > gap
                   or re.search(r"[.?!]$", cur["words"][-1]["text"]))
            if new:
                cur = {"clip": ci, "words": [], "gstart": offset + w["start"]}
                phrases.append(cur)
            cur["words"].append(w)
            cur["gend"] = offset + w["end"]
        offset += an.clip.duration
    for p in phrases:
        p["tokens"] = [norm(w["text"]) for w in p["words"] if norm(w["text"])]
        p["ended"] = bool(re.search(r"[.?!]$", p["words"][-1]["text"]))
    return phrases


def mark_retakes(analyses: list[ClipAnalysis], s: Settings) -> list[dict]:
    """Earlier phrase that is a near-copy / false start of a later one = retake -> drop earlier."""
    if not s.remove_retakes:
        return []
    phrases = build_phrases(analyses)
    found = []
    for i, a in enumerate(phrases):
        ta = a["tokens"]
        if len(ta) < 2:
            continue
        for j in range(i + 1, min(len(phrases), i + 1 + s.retake_lookahead)):
            b = phrases[j]
            if b["gstart"] - a["gend"] > s.retake_window:
                break
            tb = b["tokens"]
            if len(tb) < 2:
                continue
            full = SequenceMatcher(None, ta, tb).ratio()
            allow_prefix = len(ta) <= len(tb) and not (len(ta) == 2 and a["ended"] and j > i + 1)
            prefix = SequenceMatcher(None, ta, tb[:len(ta)]).ratio() if allow_prefix else 0.0
            if max(full, prefix) >= s.retake_threshold:
                for w in a["words"]:
                    w["status"] = "retake"
                found.append({"dropped": " ".join(w["text"] for w in a["words"]),
                              "kept": " ".join(w["text"] for w in b["words"]),
                              "score": round(max(full, prefix), 2)})
                break
    return found


def speech_keep(words: list[dict], dur: float, s: Settings) -> list[tuple[float, float]]:
    live = sorted((w for w in words if w["status"] == "keep"), key=lambda w: w["start"])
    if not live:
        return []
    raw_cuts = merge([(w["start"], w["end"]) for w in words if w["status"] in ("filler", "stutter", "retake")])
    cuts = subtract(raw_cuts, [(w["start"], w["end"]) for w in live])
    groups: list[list[float]] = []
    prev = None
    for w in live:
        has_cut = bool(groups) and any(c < w["start"] and d > groups[-1][1] for c, d in cuts)
        limit = s.max_pause
        if s.sentence_aware and prev is not None:
            limit = s.sentence_pause if _SENT_END.search(prev["text"] or "") else s.phrase_pause
        prev = w
        if groups and not has_cut and w["start"] - groups[-1][1] <= limit:
            groups[-1][1] = max(groups[-1][1], w["end"])
        else:
            groups.append([w["start"], w["end"]])
    padded = [(max(0.0, a - s.pad_before), min(dur, b + s.pad_after)) for a, b in groups]
    return subtract(merge(padded), cuts)


def silence_speech_regions(an: ClipAnalysis, s: Settings) -> list[dict]:
    """Pseudo-words from non-silent regions (engine=silence)."""
    regions = subtract([(0.0, an.clip.duration)], [x for x in an.silences if x[1] - x[0] >= s.max_pause])
    return [{"start": a, "end": b, "text": "", "status": "keep"} for a, b in regions if b - a >= 0.15]


def fill_uncovered_speech(an: ClipAnalysis, s: Settings, min_len: float = 1.5) -> int:
    """Safety net (lite mode): sound the audio level says is speech but Whisper returned no words for
    (language mix-up, skipped chunks) is kept as pseudo-words instead of being cut as silence."""
    live = [(w["start"] - 0.1, w["end"] + 0.1) for w in an.words if w["status"] == "keep"]
    regions = [(w["start"], w["end"]) for w in silence_speech_regions(an, s)]
    added = [(a, b) for a, b in subtract(regions, live) if b - a >= min_len]
    for a, b in added:
        an.words.append({"start": a, "end": b, "text": "", "status": "keep", "audio": True})
    an.words.sort(key=lambda w: w["start"])
    return len(added)


def finalize_keep(an: ClipAnalysis, s: Settings, engine: str = "auto") -> None:
    dur = an.clip.duration
    if engine == "stockshot":
        bad: list[tuple[float, float]] = []
        if s.remove_black:
            bad += an.blacks
        if s.remove_blur:
            bad += an.blurs
        if s.remove_shaky:
            bad += an.shakes
        if s.remove_unpurpose:
            bad += an.overexposed + an.dark + an.finger_covered + an.flat_empty
        bad += [(a, b) for a, b, _ in an.ai_rejects]
        minimum = max(s.broll_orphan, s.min_segment)
        base = [(s.broll_trim, dur - s.broll_trim)] if dur > 2.0 * s.broll_trim else [(0.0, dur)]
        clean = subtract(base, merge(bad))
        candidates = [(a, b) for a, b in clean if b - a >= minimum]
        if candidates:
            best = max(candidates, key=lambda iv: iv[1] - iv[0])
            an.keep = [best]
            an.kind = "broll"
        else:
            an.keep = []
            an.kind = "dropped"
            an.note = f"Tidak ada stokshot utuh minimal {minimum:.2f} dtk"
        return

    has_asr_words = any(w["status"] == "keep" and w.get("text") for w in an.words)
    min_seg = min(s.min_segment, 0.15) if (an.kind == "speech" and has_asr_words) else s.min_segment
    if an.kind == "speech":
        keep = speech_keep(an.words, dur, s)
        if s.remove_unpurpose:
            severe = merge(an.overexposed + an.dark + an.finger_covered)
            if severe:
                keep = subtract(keep, severe)
    else:  # broll
        a, b = s.broll_trim, dur - s.broll_trim
        keep = [(a, b)] if b - a > s.min_segment else [(0.0, dur)]
        if s.remove_blur:
            keep = subtract(keep, an.blurs)
        unp = (an.overexposed + an.dark + an.finger_covered + an.flat_empty) if s.remove_unpurpose else []
        junk = [(a, b) for a, b, _ in an.ai_rejects] + (an.shakes if s.remove_shaky else []) + unp
        if junk:
            keep = subtract(keep, junk)
            def orphan(a, b):
                after_junk = any(abs(a - y) < 0.05 for _, y in junk)
                before_junk = any(abs(b - x) < 0.05 for x, _ in junk)
                tail = after_junk and b >= dur - s.broll_trim - 0.05
                limit = s.broll_tail_orphan if tail else s.broll_orphan
                return (after_junk or before_junk) and b - a < limit
            keep = [(a, b) for a, b in keep if not orphan(a, b)]
        if s.broll_max:
            out, left = [], s.broll_max
            for x, y in keep:
                if left <= 0:
                    break
                out.append((x, min(y, x + left)))
                left -= out[-1][1] - x
            keep = out
    if s.remove_black:
        keep = subtract(keep, an.blacks)
    an.keep = [(a, b) for a, b in merge(keep) if b - a >= min_seg]
    if not an.keep:
        an.kind, an.note = "dropped", an.note or "tidak ada bagian yang layak"
