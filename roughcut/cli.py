"""roughcut v2 CLI."""
from __future__ import annotations

import argparse
import json
import sys

from .analyze import Settings
from .pipeline import _fmt_bytes, run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="roughcut",
        description="Roughcut Machine v2: buang duplikat, jeda/filler/retake, blur/goyang/shot gagal; "
                    "hasilkan 1 file MP4 hemat tajam + SRT + Shotlist headless + FCPXML.")
    p.add_argument("inputs", nargs="+", help="file video atau folder")
    p.add_argument("-o", "--output", help="folder output (default: <folder input>/roughcut)")
    p.add_argument("-n", "--name", help="nama hasil")
    p.add_argument("--engine", default="auto", choices=["auto", "mlx", "gemini", "silence", "stockshot"],
                   help="auto (mlx->silence), mlx (Whisper lokal), gemini (gemini-transcribe-1 online), "
                        "silence (jeda audio), stockshot (1 bagian visual utuh per klip, offline)")
    p.add_argument("--model", help="model mlx-whisper atau Gemini (default large-v3-turbo / gemini-transcribe-1)")
    p.add_argument("--lang", default="id", help="bahasa (id/ar/en/id,ar/..., 'auto' = deteksi otomatis)")
    p.add_argument("--gemini-api-key", help="API key Google Gemini (opsional, default pakai GEMINI_API_KEY env)")
    p.add_argument("--no-diarize", action="store_true", help="matikan deteksi pembicara (speaker diarization)")
    p.add_argument("--sort", default="time", choices=["time", "name", "none"])
    p.add_argument("--lite", action="store_true",
                   help="roughcut saja: klip bicara ditranskrip dan dipotong hanya di jeda "
                        "antar kalimat (>0,6 dtk) atau jeda panjang (>1,8 dtk); SRT & Shotlist tetap dibuat. "
                        "Tanpa buang filler/retake/blur/denoise/loudnorm")

    g = p.add_argument_group("pemotongan")
    g.add_argument("--max-pause", type=float, default=0.45, help="jeda > ini dipotong (detik)")
    g.add_argument("--pad-before", type=float, default=0.10)
    g.add_argument("--pad-after", type=float, default=0.18)
    g.add_argument("--silence-db", type=float, default=-35.0)
    g.add_argument("--no-dedup", action="store_true", help="jangan buang file duplikat")
    g.add_argument("--no-visual-dedup", action="store_true", help="hanya buang duplikat persis (tanpa dHash)")
    g.add_argument("--keep-fillers", action="store_true")
    g.add_argument("--keep-retakes", action="store_true")
    g.add_argument("--remove-stutter", action="store_true", help="'saya saya' -> 'saya'")
    g.add_argument("--retake-threshold", type=float, default=0.75)
    g.add_argument("--broll", default="keep", choices=["keep", "drop"])
    g.add_argument("--broll-max", type=float, help="batas durasi tiap b-roll (detik)")
    g.add_argument("--keep-black", action="store_true")
    g.add_argument("--keep-blur", action="store_true")
    g.add_argument("--keep-unpurpose", action="store_true",
                   help="jangan buang shot polos/lensa tertutup jari/silau/gelap")
    g.add_argument("--ai-curate", action="store_true",
                   help="kurasi b-roll tambahan pakai VLM lokal (MiniCPM-V)")
    g.add_argument("--keep-shaky", action="store_true",
                   help="jangan buang b-roll yang goyang/diayun (default: dibuang, juga di --lite)")

    o = p.add_argument_group("output")
    o.add_argument("--no-render", action="store_true", help="hanya FCPXML/SRT/Shotlist/laporan")
    o.add_argument("--no-fcpxml", action="store_true")
    o.add_argument("--no-srt", action="store_true")
    o.add_argument("--no-shotlist", action="store_true", help="jangan buat *_shotlist.json & *_shotlist.md")
    o.add_argument("--codec", default="hevc", choices=["hevc", "h264"],
                   help="hevc = Hemat Tajam H.265 (default), h264 = Universal")
    o.add_argument("--orientation", default="source", choices=["source", "horizontal", "vertical", "square"],
                   help="orientasi hasil (default: source = ikut klip pertama)")
    o.add_argument("--resolution", help="ukuran: source (default), 4k, 1080p, 720p, vertical, atau WxH")
    o.add_argument("--fit", default="pad", choices=["pad", "crop"],
                   help="klip beda rasio: pad = bar hitam, crop = penuhi layar")
    o.add_argument("--fps", help="mis. 30, 25, 29.97")
    o.add_argument("--denoise", action="store_true", help="bersihkan noise pakai DeepFilterNet")
    o.add_argument("--loudnorm", action="store_true", help="normalisasi -14 LUFS (TikTok/IG)")
    o.add_argument("--json", action="store_true", help="cetak laporan JSON ke stdout")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    s = Settings(
        max_pause=a.max_pause, pad_before=a.pad_before, pad_after=a.pad_after,
        silence_db=a.silence_db, remove_fillers=not a.keep_fillers,
        remove_retakes=not a.keep_retakes, remove_stutter=a.remove_stutter,
        retake_threshold=a.retake_threshold, broll=a.broll, broll_max=a.broll_max,
        remove_black=not a.keep_black, remove_blur=not a.keep_blur,
        remove_shaky=not a.keep_shaky,
        dedup=not a.no_dedup, dedup_visual=not a.no_visual_dedup,
        remove_unpurpose=not a.keep_unpurpose,
    )
    try:
        r = run(a.inputs, output_dir=a.output, name=a.name, engine=a.engine, model=a.model,
                lang=None if a.lang == "auto" else a.lang, settings=s,
                render_video=not a.no_render, fcpxml=not a.no_fcpxml, srt=not a.no_srt,
                resolution=a.resolution, fps=a.fps, loudnorm=a.loudnorm, sort=a.sort, fit=a.fit, denoise=a.denoise,
                lite=a.lite, ai_curate=a.ai_curate, codec=a.codec, orientation=a.orientation,
                shotlist=not a.no_shotlist, diarize=not a.no_diarize, gemini_api_key=a.gemini_api_key)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}", file=sys.stderr)
        return 1
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    else:
        print(f"Durasi : {r['duration_in']:.1f}s -> {r['duration_out']:.1f}s (hemat {r['saved_pct']}%)")
        if r.get("bytes_out"):
            print(f"Storage: {_fmt_bytes(r['bytes_in'])} -> {_fmt_bytes(r['bytes_out'])} (hemat {r['bytes_saved_pct']}%)")
        if r.get("duplicates_removed"):
            print(f"Duplikat dibuang: {r['duplicates_removed']} file")
        for k, v in r["outputs"].items():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
