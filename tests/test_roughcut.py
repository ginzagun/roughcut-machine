from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import anyio

from roughcut import analyze as A
from roughcut import denoise as DN
from roughcut import export as E
from roughcut import mcp_server, pipeline, probe


def _parse_fcpxml_sec(val: str) -> Fraction:
    assert val.endswith("s"), val
    return Fraction(val[:-1])


def _make_clip(path: Path, dur: float = 3.0, fps: int | str = 30, creation_time: str | None = None) -> Path:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"testsrc=size=320x240:rate={fps}:duration={dur}",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
    ]
    if creation_time:
        cmd += ["-metadata", f"creation_time={creation_time}"]
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path


class RoughcutTests(unittest.TestCase):
    def test_filler_and_stutter_actually_cut(self):
        words = [
            {"start": 0.00, "end": 0.30, "text": "Jadi", "status": "keep"},
            {"start": 0.32, "end": 0.65, "text": "eee", "status": "keep"},
            {"start": 0.68, "end": 1.00, "text": "hari", "status": "keep"},
        ]
        s = A.Settings()
        A.mark_fillers(words, s)
        keep = A.speech_keep(words, 2.0, s)
        self.assertEqual(words[1]["status"], "filler")
        self.assertEqual(len(keep), 2)
        for a, b in keep:
            self.assertLessEqual(max(0.0, min(b, 0.65) - max(a, 0.32)), 1e-6)

        # Short leading word ("Ya,") before a filler must not be dropped by finalize_keep
        clip = probe.Clip(path=Path("x.mp4"), duration=2.0, has_video=True, has_audio=True)
        an = A.ClipAnalysis(clip=clip, words=[
            {"start": 0.04, "end": 0.20, "text": "Ya,", "status": "keep"},
            {"start": 0.22, "end": 0.60, "text": "emm", "status": "keep"},
            {"start": 0.64, "end": 1.20, "text": "lanjut.", "status": "keep"},
        ])
        A.mark_fillers(an.words, s)
        A.finalize_keep(an, s)
        self.assertEqual(len(an.keep), 2)
        self.assertLessEqual(an.keep[0][1], 0.22)
        self.assertGreaterEqual(an.keep[1][0], 0.60)

        # Stutter ("saya saya") must also be cut from video intervals
        words2 = [
            {"start": 0.70, "end": 0.98, "text": "kalau", "status": "keep"},
            {"start": 1.00, "end": 1.25, "text": "saya", "status": "keep"},
            {"start": 1.30, "end": 1.55, "text": "saya", "status": "keep"},
        ]
        s2 = A.Settings(remove_stutter=True)
        A.mark_fillers(words2, s2)
        keep2 = A.speech_keep(words2, 2.0, s2)
        self.assertEqual(words2[1]["status"], "stutter")
        for a, b in keep2:
            self.assertLessEqual(max(0.0, min(b, 1.25) - max(a, 1.00)), 1e-6)

    def test_retakes_and_two_word_sentence_guard(self):
        c = probe.Clip(path=Path("a.mp4"), duration=15.0, has_video=True, has_audio=True)
        an = A.ClipAnalysis(clip=c, words=[
            {"start": 0.2, "end": 0.5, "text": "Oke", "status": "keep"},
            {"start": 0.5, "end": 0.9, "text": "siap.", "status": "keep"},
            {"start": 2.0, "end": 2.4, "text": "Halo", "status": "keep"},
            {"start": 2.4, "end": 2.8, "text": "nama", "status": "keep"},
            {"start": 2.8, "end": 3.2, "text": "saya", "status": "keep"},
            {"start": 4.2, "end": 4.6, "text": "Halo", "status": "keep"},
            {"start": 4.6, "end": 5.0, "text": "nama", "status": "keep"},
            {"start": 5.0, "end": 5.4, "text": "saya", "status": "keep"},
            {"start": 5.4, "end": 5.9, "text": "Budi.", "status": "keep"},
            {"start": 8.0, "end": 8.3, "text": "Oke", "status": "keep"},
            {"start": 8.3, "end": 8.7, "text": "siap", "status": "keep"},
            {"start": 8.7, "end": 9.2, "text": "kita", "status": "keep"},
            {"start": 9.2, "end": 9.7, "text": "mulai.", "status": "keep"},
        ])
        retakes = A.mark_retakes([an], A.Settings())
        self.assertEqual(len(retakes), 1)
        self.assertEqual(retakes[0]["dropped"], "Halo nama saya")
        # "Oke siap." (finished 2-word sentence) was NOT falsely dropped by later "Oke siap kita mulai."
        self.assertEqual(an.words[0]["status"], "keep")
        self.assertEqual(an.words[1]["status"], "keep")

    def test_fcpxml_ntsc_and_mixed_fps_frame_boundaries(self):
        c0 = probe.Clip(path=Path("/tmp/speech.mov"), duration=5.0, has_video=True, has_audio=True,
                        fps=Fraction(30000, 1001), timecode_start=10.0)
        c1 = probe.Clip(path=Path("/tmp/broll60.mp4"), duration=4.0, has_video=True, has_audio=True,
                        fps=Fraction(60, 1), timecode_start=0.0)
        seq_fps = probe.snap_fps(Fraction("29.97"))
        self.assertEqual(seq_fps, Fraction(30000, 1001))

        segs = [
            {"clip_idx": 0, "src": c0.path, "has_audio": True, "start_f": 15, "start": 15 / float(seq_fps), "frames": 45},
            {"clip_idx": 1, "src": c1.path, "has_audio": True, "start_f": 10, "start": 10 / float(seq_fps), "frames": 37},
        ]
        with tempfile.TemporaryDirectory() as td:
            out = E.write_fcpxml(segs, [c0, c1], Path(td) / "test.fcpxml", "test", 1920, 1080, seq_fps)
            root = ET.parse(out).getroot()
            fmts = {f.attrib["id"]: _parse_fcpxml_sec(f.attrib["frameDuration"]) for f in root.findall("./resources/format")}
            assets = {a.attrib["id"]: a for a in root.findall("./resources/asset")}
            seq = root.find("./library/event/project/sequence")
            seq_fd = fmts[seq.attrib["format"]]
            self.assertEqual(seq_fd, Fraction(1001, 30000))

            for a in assets.values():
                afd = fmts[a.attrib["format"]]
                self.assertEqual((_parse_fcpxml_sec(a.attrib["start"]) / afd).denominator, 1)
                self.assertEqual((_parse_fcpxml_sec(a.attrib["duration"]) / afd).denominator, 1)

            for ac in seq.findall("./spine/asset-clip"):
                a = assets[ac.attrib["ref"]]
                afd = fmts[a.attrib["format"]]
                self.assertEqual((_parse_fcpxml_sec(ac.attrib["start"]) / afd).denominator, 1)
                self.assertEqual((_parse_fcpxml_sec(ac.attrib["offset"]) / seq_fd).denominator, 1)
                self.assertEqual((_parse_fcpxml_sec(ac.attrib["duration"]) / seq_fd).denominator, 1)

    def test_collect_inputs_mixed_timezones_and_missing_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # 11:10+07:00 == 04:10Z (earliest)
            c_wib = _make_clip(td / "z_first.mp4", dur=1.0, creation_time="2026-11-30T11:10:00+07:00")
            # No creation_time, mtime = 04:12Z (middle)
            c_nometa = _make_clip(td / "m_second.mp4", dur=1.0)
            mid_ts = datetime(2026, 11, 30, 4, 12, 0, tzinfo=timezone.utc).timestamp()
            os.utime(c_nometa, (mid_ts, mid_ts))
            # 04:15Z (latest)
            c_utc = _make_clip(td / "a_third.mp4", dur=1.0, creation_time="2026-11-30T04:15:00.000000Z")
            # Previous roughcut output inside input dir must be ignored
            _make_clip(td / "prev_roughcut.mp4", dur=1.0)

            ordered = probe.collect_inputs([td], sort="time")
            self.assertEqual([p.name for p in ordered], ["z_first.mp4", "m_second.mp4", "a_third.mp4"])

    def test_e2e_apostrophe_path_denoise_and_mcp_auto_lang(self):
        with tempfile.TemporaryDirectory() as base:
            work = Path(base) / "Jum'at shooting"
            work.mkdir()
            c1 = _make_clip(work / "clip1.mp4", dur=2.5)
            if DN.available():
                cleaned = DN.denoise_clip(c1, work / ".cache", atten_db=18)
                self.assertTrue(cleaned.exists() and cleaned.stat().st_size > 1000)

            words_fn = lambda _clip: [
                {"start": 0.15, "end": 0.55, "text": "Halo"},
                {"start": 0.60, "end": 0.95, "text": "eee"},
                {"start": 1.60, "end": 2.10, "text": "semua."},
            ]
            rep = pipeline.run(
                [str(c1)], output_dir=str(work / "out"), fps="29.97",
                denoise=False, transcriber=words_fn,
            )
            self.assertEqual(rep["segments"], 2)
            self.assertTrue(Path(rep["outputs"]["video"]).exists())
            self.assertTrue(Path(rep["outputs"]["fcpxml"]).exists())
            self.assertTrue(Path(rep["outputs"]["srt"]).exists())
            srt_txt = Path(rep["outputs"]["srt"]).read_text(encoding="utf-8")
            self.assertIn("Halo", srt_txt)
            self.assertNotIn("eee", srt_txt)

            # MCP tool with lang="auto"
            mcp_res = anyio.run(
                lambda: mcp_server.roughcut(
                    [str(c1)], output_dir=str(work / "mcp_out"),
                    render_video=False, engine="silence", lang="auto",
                )
            )
            self.assertEqual(mcp_res["engine"], "silence")


class ProgressAndModelTests(unittest.TestCase):
    def test_mlx_model_uses_local_snapshot_without_hf_home(self):
        from roughcut import transcribe as T
        with tempfile.TemporaryDirectory() as home:
            snap = (Path(home) / "models/huggingface/hub/models--mlx-community--whisper-large-v3-turbo"
                    / "snapshots/abc123")
            snap.mkdir(parents=True)
            (snap / "config.json").write_text("{}")
            (snap / "weights.safetensors").write_bytes(b"x")
            old = {k: os.environ.pop(k, None) for k in ("HF_HOME", "HF_HUB_CACHE", "HOME")}
            os.environ["HOME"] = home
            try:
                self.assertEqual(T._default_model("mlx"), str(snap))
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_pipeline_emits_monotonic_progress_to_100(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as base:
            work = Path(base)
            c1 = _make_clip(work / "a.mp4", dur=2.0)
            c2 = _make_clip(work / "b.mp4", dur=2.0)
            words_fn = lambda _clip: [{"start": 0.2, "end": 1.6, "text": "Halo semua."}]
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                pipeline.run([str(c1), str(c2)], output_dir=str(work / "out"), transcriber=words_fn)
            vals = [float(l.split()[2]) for l in buf.getvalue().splitlines()
                    if l.startswith("[roughcut] @progress ")]
            self.assertGreater(len(vals), 4, buf.getvalue())
            self.assertEqual(vals, sorted(vals))
            self.assertAlmostEqual(vals[-1], 1.0)


class LiteModeTests(unittest.TestCase):
    def test_lite_skips_whisper_srt_and_extras(self):
        import contextlib
        import io
        import json
        from roughcut import cli
        with tempfile.TemporaryDirectory() as base:
            work = Path(base)
            # Completely silent b-roll clip (no speech regions) skips transcription in lite mode
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=2.0",
                "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=2.0",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(work / "a.mp4")], check=True)

            def boom(_clip):
                raise AssertionError("lite mode must not transcribe completely silent b-roll")

            rep = pipeline.run([str(work)], output_dir=str(work / "out"), lite=True,
                               denoise=True, loudnorm=True, transcriber=boom, render_video=False)
            self.assertEqual(rep["clips"][0]["kind"], "broll")
            self.assertEqual(rep["mode"], "ringan")
            self.assertNotIn("srt", rep["outputs"])
            self.assertIn("fcpxml", rep["outputs"])
            self.assertIn("report", rep["outputs"])
            self.assertFalse(rep["settings"]["remove_retakes"])
            self.assertFalse(rep["settings"]["remove_fillers"])
            self.assertFalse(rep["settings"]["remove_blur"])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                code = cli.main([str(work), "--lite", "--no-render", "-o", str(work / "cli"), "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(buf.getvalue())["mode"], "ringan")

    def test_lite_transcribes_noisy_room_and_writes_srt(self):
        import json
        import types
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as base:
            work = Path(base)
            # Continuous room audio >95% above -35 dB (simulating a seminar hall)
            _make_clip(work / "seminar.mp4", dur=3.0)

            class FakeFiles:
                def upload(self, file):
                    return types.SimpleNamespace(uri="files/sem1", mime_type="audio/mpeg", name="files/sem1")

                def delete(self, name):
                    pass

            class FakeInteractions:
                def create(self, model, input, generation_config):
                    anns = [
                        types.SimpleNamespace(type="word_info", text="Materi", start_offset="0.200s", end_offset="1.100s", speaker="spk_1"),
                        types.SimpleNamespace(type="word_info", text="seminar.", start_offset="1.150s", end_offset="2.400s", speaker="spk_1"),
                    ]
                    out = types.SimpleNamespace(type="text", text="Materi seminar.", annotations=anns)
                    return types.SimpleNamespace(outputs=[out])

            class FakeClient:
                def __init__(self, api_key=None, http_options=None):
                    self.files = FakeFiles()
                    self.interactions = FakeInteractions()

            with patch("google.genai.Client", FakeClient):
                rep = pipeline.run([str(work / "seminar.mp4")], output_dir=str(work / "out"),
                                   engine="gemini", gemini_api_key="test-key", lite=True, render_video=False)
            self.assertEqual(rep["engine"], "gemini")
            self.assertEqual(rep["clips"][0]["kind"], "speech")
            self.assertIn("srt", rep["outputs"])
            self.assertIn("shotlist_json", rep["outputs"])
            rep_json = json.loads((work / "out" / "seminar_report.json").read_text(encoding="utf-8"))
            self.assertIn("report", rep_json["outputs"])


    def test_lite_transcribes_speech_and_cuts_only_between_sentences(self):
        with tempfile.TemporaryDirectory() as base:
            work = Path(base)
            bursts = [(0.5, 2.0), (2.7, 4.0), (4.8, 6.0), (7.5, 9.0)]
            expr = "+".join(f"between(t\\,{a}\\,{b})" for a, b in bursts)
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=10",
                "-f", "lavfi", "-i", f"aevalsrc=0.5*sin(2*PI*300*t)*({expr}):s=48000:d=10",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(work / "s.mp4")],
                check=True)
            called = []

            def asr(_clip):
                called.append(1)
                return [{"start": 0.5, "end": 2.0, "text": "Halo semua."},   # sentence end, gap 0.7 -> cut
                        {"start": 2.7, "end": 4.0, "text": "saya guru"},     # mid-sentence, gap 0.8 -> keep
                        {"start": 4.8, "end": 6.0, "text": "di sini."},      # gap 1.5 -> cut
                        {"start": 7.5, "end": 9.0, "text": "Terima kasih."}]

            rep = pipeline.run([str(work / "s.mp4")], output_dir=str(work / "out"), lite=True,
                               render_video=False, transcriber=asr)
            self.assertEqual(called, [1])
            self.assertEqual(rep["clips"][0]["kind"], "speech")
            self.assertEqual(rep["segments"], 3, rep)


def _make_shaky_clip(path: Path, a: float = 3, b: float = 7, total: float = 10) -> Path:
    """Still textured frame; seconds a-b shake hard (camera swung around), rest is steady."""
    still = path.with_suffix(".png")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=720x400",
                    "-frames:v", "1", str(still)], check=True)
    shake = "if(between(t," + f"{a},{b}" + "),{a}*sin(t*{f}),0)"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-loop", "1", "-t", str(total), "-i", str(still),
        "-f", "lavfi", "-i", f"anoisesrc=d={total}:a=0.3",
        "-vf", "fps=30,crop=640:360:x='40+" + shake.format(a=38, f=23) + "':y='20+" + shake.format(a=19, f=31) + "'",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


class ShakeTests(unittest.TestCase):
    def test_detects_shaky_stretch_only(self):
        with tempfile.TemporaryDirectory() as base:
            clip = probe.probe(_make_shaky_clip(Path(base) / "shaky.mp4"))
            res = A.detect_bad_footage(clip, A.Settings())
            self.assertEqual(len(res["shaky"]), 1, res)
            a, b = res["shaky"][0]
            self.assertTrue(2.4 <= a <= 3.4 and 6.6 <= b <= 8.1, res)   # + settling
            self.assertEqual(res["blur"], [])

    def test_short_whip_is_kept(self):
        """1.5 s of fast motion (e.g. panning with a passing horse) is usable footage."""
        with tempfile.TemporaryDirectory() as base:
            clip = probe.probe(_make_shaky_clip(Path(base) / "whip.mp4", a=4, b=5.5, total=9))
            self.assertEqual(A.detect_bad_footage(clip, A.Settings())["shaky"], [])

    def test_lite_broll_drops_shaky_part(self):
        with tempfile.TemporaryDirectory() as base:
            work = Path(base)
            _make_shaky_clip(work / "shaky.mp4", a=5, b=9, total=17)
            rep = pipeline.run([str(work / "shaky.mp4")], output_dir=str(work / "out"),
                               lite=True, render_video=False)
            c = rep["clips"][0]
            self.assertEqual(c["kind"], "broll")
            self.assertEqual(len(c["shaky"]), 1)
            self.assertLess(c["kept"], 12.0)     # 4 s swing (+ settling) gone
            self.assertGreater(c["kept"], 9.5)   # head + long (>= 5 s) tail stay


class CurateTests(unittest.TestCase):
    def test_parse_verdict_variants(self):
        from roughcut import curate as C
        self.assertEqual(C.parse_verdict('{"score": 2, "reason": "menyorot langit"}'), (2, "menyorot langit"))
        self.assertEqual(C.parse_verdict('<think>hmm</think>\n```json\n{"score":5,"reason":"kuda jelas"}\n```'),
                         (5, "kuda jelas"))
        self.assertEqual(C.parse_verdict("Score: 1 - lensa tertutup jari")[0], 1)
        self.assertEqual(C.parse_verdict("tidak tahu"), (None, ""))

    def test_curate_clip_needs_sustained_bad_frames(self):
        from roughcut import curate as C
        with tempfile.TemporaryDirectory() as base:
            clip = probe.probe(_make_clip(Path(base) / "c.mp4", dur=10.0))
            bad_t = {2.5, 5.5, 6.5, 7.5}           # frames sit mid-second; 2.5 alone = blip
            seen = []

            def judge(t, _jpeg):
                seen.append(t)
                return (1, "tanpa objek") if t in bad_t else (4, "ok")

            out = C.curate_clip(clip, judge, step=1.0, min_bad=2.0, skip=[(8.9, 10.0)])
            self.assertEqual(len(out), 1, out)
            a, b, why = out[0]
            self.assertTrue(4.9 <= a <= 5.1 and 7.9 <= b <= 8.1, out)
            self.assertEqual(why, "tanpa objek")
            self.assertNotIn(9.5, seen)              # frames inside skip are not judged
            self.assertEqual(seen, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5])

    def test_pipeline_applies_ai_curator_to_broll(self):
        with tempfile.TemporaryDirectory() as base:
            work = Path(base)
            _make_clip(work / "b.mp4", dur=8.0)

            def curator(clip, skip, on_progress):
                return [(3.0, 6.0, "menyorot tanah")]

            rep = pipeline.run([str(work / "b.mp4")], output_dir=str(work / "out"), lite=True,
                               render_video=False, ai_curate=True, curator=curator)
            c = rep["clips"][0]
            self.assertEqual(c["ai"], [{"start": 3.0, "end": 6.0, "reason": "menyorot tanah"}])
            self.assertLess(c["kept"], 5.0)
            md = Path(rep["outputs"]["report"]).read_text(encoding="utf-8")
            self.assertIn("menyorot tanah", md)


class OrphanTests(unittest.TestCase):
    def test_short_leftover_next_to_junk_is_dropped(self):
        with tempfile.TemporaryDirectory() as base:
            work = Path(base)
            _make_clip(work / "b.mp4", dur=10.0)
            rep = pipeline.run([str(work / "b.mp4")], output_dir=str(work / "out"), lite=True,
                               render_video=False, ai_curate=True,
                               curator=lambda clip, skip, cb: [(6.0, 8.0, "tanpa objek")])
            c = rep["clips"][0]
            self.assertAlmostEqual(c["kept"], 5.7, delta=0.15)   # 0.3-6.0 kept, 8.0-9.7 orphan dropped

    def test_tail_after_junk_dropped_but_head_kept(self):
        with tempfile.TemporaryDirectory() as base:
            work = Path(base)
            _make_clip(work / "b.mp4", dur=12.0)
            rep = pipeline.run([str(work / "b.mp4")], output_dir=str(work / "out"), lite=True,
                               render_video=False, ai_curate=True,
                               curator=lambda clip, skip, cb: [(4.0, 8.0, "menyorot tanah")])
            # head 0.3-4.0 (3.7 s, before the junk) stays; tail 8.0-11.7 (3.7 s < 5 s) goes
            self.assertAlmostEqual(rep["clips"][0]["kept"], 3.7, delta=0.15)


class V2Tests(unittest.TestCase):
    def test_dedup_exact_and_visual(self):
        import shutil
        from roughcut import dedup as DD
        with tempfile.TemporaryDirectory() as base:
            work = Path(base)
            orig = work / "01_orig.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30:duration=3",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", str(orig)], check=True)
            exact_copy = work / "02_exact.mp4"
            shutil.copy2(orig, exact_copy)
            low_reenc = work / "00_low.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-i", str(orig), "-vf", "scale=640:360",
                "-c:v", "libx264", "-crf", "28", "-c:a", "aac", str(low_reenc)], check=True)
            other = work / "03_other.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "mandelbrot=size=1280x720:rate=30",
                "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(other)], check=True)

            kept_paths, exact_skips = DD.dedup_exact([low_reenc, orig, exact_copy, other])
            self.assertEqual(len(exact_skips), 1)
            self.assertEqual(exact_skips[0].path, exact_copy)
            clips = [probe.probe(p) for p in kept_paths]
            vis_kept, vis_skips = DD.dedup_visual(clips)
            self.assertEqual(len(vis_skips), 1)
            self.assertEqual(vis_skips[0].path.resolve(), low_reenc.resolve())
            self.assertEqual(vis_skips[0].duplicate_of.resolve(), orig.resolve())
            self.assertEqual(len(vis_kept), 2)

    def test_unpurpose_cv_detectors(self):
        with tempfile.TemporaryDirectory() as base:
            work = Path(base)
            s = A.Settings()

            over = work / "over.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                            "-i", "color=c=#fcfcfc:s=320x180:r=15:d=3",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(over)], check=True)
            self.assertTrue(A.detect_bad_footage(probe.probe(over), s)["overexposed"])

            finger = work / "finger.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                            "-i", "color=c=#8a2218:s=320x180:r=15:d=3",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(finger)], check=True)
            self.assertTrue(A.detect_bad_footage(probe.probe(finger), s)["finger_covered"])

            flat = work / "flat.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                            "-i", "color=c=#7da7d9:s=320x180:r=15:d=4",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(flat)], check=True)
            self.assertTrue(A.detect_bad_footage(probe.probe(flat), s)["flat_empty"])

    def test_target_dimensions_matrix(self):
        self.assertEqual(pipeline.target_dimensions(3840, 2160, "source", "source"), (3840, 2160))
        self.assertEqual(pipeline.target_dimensions(3840, 2160, "vertical", "source"), (2160, 3840))
        self.assertEqual(pipeline.target_dimensions(1080, 1920, "horizontal", "source"), (1920, 1080))
        self.assertEqual(pipeline.target_dimensions(1080, 1920, "square", "4k"), (2160, 2160))
        self.assertEqual(pipeline.target_dimensions(1920, 1080, "vertical", "1080p"), (1080, 1920))
        self.assertEqual(pipeline.target_dimensions(1080, 1920, "horizontal", "720p"), (1280, 720))
        self.assertEqual(pipeline.target_dimensions(1920, 1080, "source", "vertical"), (1080, 1920))

    def test_gemini_transcribe_1_parser_and_client(self):
        import types
        from unittest.mock import patch
        from roughcut import transcribe as T

        self.assertEqual(T.map_language_codes("id,ar"), ["id-ID", "ar-SA"])
        self.assertIsNone(T.map_language_codes("auto"))
        self.assertIn("gemini", T.available_engines())

        calls = {}

        class FakeFiles:
            def upload(self, file):
                calls["upload"] = file
                return types.SimpleNamespace(uri="files/abc123", mime_type="audio/mpeg", name="files/abc123")

            def delete(self, name):
                calls["deleted"] = name

        class FakeInteractions:
            def create(self, model, input, generation_config):
                calls["model"] = model
                calls["input"] = input
                calls["generation_config"] = generation_config
                anns = [
                    types.SimpleNamespace(type="word_info", text="Assalamualaikum", start_offset="0.100s", end_offset="0.600s", speaker="spk_1"),
                    types.SimpleNamespace(type="word_info", text="semua.", start_offset="0.650s", end_offset="1.100s", speaker="spk_1"),
                    types.SimpleNamespace(type="word_info", text="Waalaikumsalam.", start_offset="1.400s", end_offset="2.000s", speaker="spk_2"),
                ]
                out = types.SimpleNamespace(type="text", text="Assalamualaikum semua. Waalaikumsalam.", annotations=anns)
                return types.SimpleNamespace(outputs=[out])

        class FakeClient:
            def __init__(self, api_key=None, http_options=None):
                calls["api_key"] = api_key
                calls["http_options"] = http_options
                self.files = FakeFiles()
                self.interactions = FakeInteractions()

        with tempfile.TemporaryDirectory() as base:
            mp3 = Path(base) / "clip.mp3"
            mp3.write_bytes(b"fake-mp3")
            with patch("google.genai.Client", FakeClient):
                words = T.transcribe(mp3, "gemini", None, "id,ar", api_key="test-key-123", diarize=True)

        self.assertEqual(calls["model"], "gemini-transcribe-1")
        self.assertEqual(calls["http_options"], {"api_version": "v1beta"})
        self.assertEqual(calls["api_key"], "test-key-123")
        self.assertEqual(calls["deleted"], "files/abc123")
        tc = calls["generation_config"]["transcription_config"]
        self.assertEqual(tc["language_codes"], ["id-ID", "ar-SA"])
        self.assertEqual(tc["timestamp_granularities"], ["word"])
        self.assertEqual(tc["diarization_mode"], "speaker")
        self.assertEqual(len(words), 3)
        self.assertEqual(words[0]["speaker"], "spk_1")
        self.assertEqual(words[2]["speaker"], "spk_2")
        self.assertAlmostEqual(words[0]["start"], 0.1)

    def test_derivative_products_mp4_hevc_srt_and_shotlist(self):
        import json as _json
        import shutil
        with tempfile.TemporaryDirectory() as base:
            work = Path(base) / "wisuda"
            work.mkdir()
            c1 = work / "01_interview.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=4",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(c1)], check=True)
            c1_dup = work / "02_interview_copy.mp4"
            shutil.copy2(c1, c1_dup)

            words_fn = lambda _clip: [
                {"start": 0.2, "end": 0.6, "text": "Selamat", "speaker": "spk_1"},
                {"start": 0.6, "end": 1.1, "text": "datang.", "speaker": "spk_1"},
                {"start": 2.2, "end": 2.8, "text": "Terima", "speaker": "spk_2"},
                {"start": 2.8, "end": 3.5, "text": "kasih.", "speaker": "spk_2"},
            ]
            rep = pipeline.run(
                [str(work)], output_dir=str(work / "out"),
                transcriber=words_fn, codec="hevc", render_video=True, shotlist=True,
            )
            self.assertEqual(rep["version"], "2.1.0")
            self.assertEqual(rep["duplicates_removed"], 1)
            self.assertGreater(rep["bytes_in"], 0)
            self.assertGreater(rep["bytes_out"], 0)
            for key in ("video", "srt", "shotlist_json", "shotlist_md", "fcpxml", "report"):
                self.assertIn(key, rep["outputs"], rep["outputs"])
                self.assertTrue(Path(rep["outputs"][key]).exists(), key)

            out_clip = probe.probe(rep["outputs"]["video"])
            self.assertEqual(out_clip.codec_name, "hevc")

            srt_text = Path(rep["outputs"]["srt"]).read_text(encoding="utf-8")
            self.assertIn("[Speaker 1] Selamat datang.", srt_text)
            self.assertIn("[Speaker 2] Terima kasih.", srt_text)

            sl = _json.loads(Path(rep["outputs"]["shotlist_json"]).read_text(encoding="utf-8"))
            self.assertEqual(sl["schema_version"], "2.0")
            self.assertEqual(len(sl["shots"]), 2)
            self.assertEqual(sl["shots"][0]["shot_id"], "S001")
            self.assertEqual(sl["shots"][0]["srt_cues"], [1])
            self.assertEqual(sl["shots"][1]["srt_cues"], [2])
            self.assertEqual(len(sl["script_blocks"]), 2)
            self.assertIn("S001", Path(rep["outputs"]["shotlist_md"]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()


def test_report_cuts_flag_mid_sentence():
    from roughcut import analyze as A
    from roughcut.pipeline import _cuts, _report_md
    an = A.ClipAnalysis(clip=None)
    an.words = [dict(text="Halo", start=0.0, end=0.4, status="keep"),
                dict(text="semua.", start=0.4, end=0.9, status="keep"),
                dict(text="Hari", start=3.0, end=3.3, status="keep"),
                dict(text="ini", start=3.3, end=3.6, status="keep"),
                dict(text="kita", start=6.0, end=6.3, status="keep"),
                dict(text="belajar.", start=6.3, end=6.9, status="keep")]
    an.keep = [(0.0, 1.0), (3.0, 3.7), (6.0, 7.0)]
    c = _cuts(an)
    assert [x["mid_end"] for x in c] == [False, True, False]
    assert c[2]["mid_start"] is True and c[0]["text"] == "Halo semua."
    r = {"name": "x", "mode": "ringan", "engine": "mlx", "duration_in": 10, "duration_out": 5, "saved_pct": 50,
         "segments": 3, "format": {"width": 1, "height": 1, "fps": 25}, "elapsed_s": 1, "retakes": [],
         "clips": [{"file": "a.mp4", "kind": "speech", "note": "", "duration": 10, "kept": 2.7,
                    "removed_words": {}, "black": [], "blur": [], "shaky": [], "ai": [], "cuts": c}]}
    md = _report_md(r)
    assert "memotong di tengah kalimat: 1" in md and "⚠" in md


def test_lite_keeps_speech_whisper_missed():
    from types import SimpleNamespace
    from roughcut import analyze as A
    s = A.Settings(max_pause=0.6)
    an = A.ClipAnalysis(clip=SimpleNamespace(duration=20.0))
    an.silences = [(0.0, 2.0), (5.0, 8.0), (14.0, 20.0)]   # sound at 2-5 and 8-14
    an.words = [dict(text="halo.", start=2.2, end=4.8, status="keep")]
    assert A.fill_uncovered_speech(an, s) == 1             # 8-14 had sound but no words
    from dataclasses import replace
    keep = A.speech_keep(an.words, 20.0, replace(s, sentence_aware=True, sentence_pause=0.6, phrase_pause=1.8))
    assert any(a <= 8.5 and b >= 13.5 for a, b in keep)


def test_python_stockshot_mode_and_swing_detectors():
    from types import SimpleNamespace
    from roughcut import analyze as A

    # Stockshot ignores ambient silence gaps and keeps one longest clean segment >= 2.5s
    s = A.Settings()
    an = A.ClipAnalysis(clip=SimpleNamespace(duration=9.6))
    an.silences = [(0.0, 2.0), (2.4, 7.0), (7.4, 9.6)]
    an.blacks = [(3.5, 4.0)]
    an.shakes = [(8.7, 9.6)]
    A.finalize_keep(an, s, engine="stockshot")
    assert an.kind == "broll"
    assert an.keep == [(4.0, 8.7)]

    # Start & stop swing detectors
    delta_tail = [3.0] * 34
    delta_tail[32] = 41.0
    assert A.stop_swing(delta_tail, 6.0, 5.76) is None
    delta_tail[31] = 32.0
    delta_tail[33] = 21.0
    st, en = A.stop_swing(delta_tail, 6.0, 5.76)
    assert 5.0 <= st <= 5.3 and en == 5.76

    delta_head = [3.0] * 34
    delta_head[0] = 24.0
    delta_head[1] = 35.0
    delta_head[2] = 28.0
    hst, hen = A.start_swing(delta_head, 6.0, 5.76)
    assert hst == 0.0 and 0.4 <= hen <= 1.0
    assert A.start_swing([31.0] * 34, 6.0, 5.76) is None

    # Silence mode (no real ASR words) must honor min_segment instead of clamping to 0.15s
    an_sil = A.ClipAnalysis(clip=SimpleNamespace(duration=5.0), kind="speech")
    an_sil.words = [{"start": 1.0, "end": 1.25, "text": "", "status": "keep"}]
    A.finalize_keep(an_sil, A.Settings(pad_before=0.0, pad_after=0.0, min_segment=0.35), engine="silence")
    assert an_sil.kind == "dropped" and an_sil.keep == []


def test_python_fcpxml_asset_duration_epsilon_rounding():
    from fractions import Fraction
    from roughcut.export import write_fcpxml
    from roughcut.probe import Clip
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "C0062.MP4"
        clip = Clip(path=p, duration=17.761, has_video=True, has_audio=True,
                    width=1920, height=1080, fps=Fraction(25))
        seg = {"clip_idx": 0, "start": 0.0, "frames": 444}
        out = Path(td) / "eps.fcpxml"
        write_fcpxml([seg], [clip], out, "eps", 1920, 1080, Fraction(25))
        xml = out.read_text(encoding="utf-8")
        assert 'duration="444/25s"' in xml
        assert 'duration="445/25s"' not in xml
