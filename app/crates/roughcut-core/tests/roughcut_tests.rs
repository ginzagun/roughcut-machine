use roughcut_core::analyze::{
    classify_and_finalize, detect_visual_issues, ClipAnalysis, ClipKind, CodecPreset,
    OrientationPreset, ResolutionPreset, Settings,
};
use roughcut_core::dedup::{dedup_exact, dedup_visual};
use roughcut_core::denoise::denoise_clip;
use roughcut_core::export::write_fcpxml;
use roughcut_core::ffmpeg::ToolPaths;
use roughcut_core::gemini::{map_language_codes, parse_gemini_interaction};
use roughcut_core::intervals::{bad_runs, merge, prune_orphans, subtract};
use roughcut_core::pipeline::{run, should_transcribe_gemini, target_dimensions};
use roughcut_core::probe::{probe, Clip};
use roughcut_core::rational::{snap_fps, Rational};
use roughcut_core::render::Segment;
use roughcut_core::report::FormatInfo;
use roughcut_core::shotlist::{write_shotlist, ShotlistSummary};
use roughcut_core::speech::{mark_fillers, mark_retakes, refine_words, speech_keep, Word, WordStatus};
use roughcut_core::srt::write_srt;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("rc_test_{prefix}_{nanos}"));
        fs::create_dir_all(&p).unwrap();
        let p = fs::canonicalize(&p).unwrap_or(p);
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn gen_ffmpeg(tools: &ToolPaths, args: &[&str], out: &Path) {
    let mut cmd = Command::new(&tools.ffmpeg);
    cmd.arg("-y").arg("-v").arg("error").args(args).arg(out);
    let st = cmd.status().expect("spawn ffmpeg");
    assert!(st.success(), "ffmpeg failed generating {}", out.display());
}

#[test]
fn test_rational_and_fcpxml_ntsc_mixed_fps() {
    assert_eq!(snap_fps(Rational::from_str_ratio("30000/1001")), Rational::new_unchecked(30000, 1001));
    assert_eq!(snap_fps(Rational::from_f64_approx(29.97)), Rational::new_unchecked(30000, 1001));
    assert_eq!(snap_fps(Rational::from_f64_approx(23.976)), Rational::new_unchecked(24000, 1001));
    assert_eq!(Rational::new_unchecked(30000, 1001).fcpxml_frame_duration(), "1001/30000s");
    assert_eq!(Rational::new_unchecked(30000, 1001).fcpxml_time(30), "1001/1000s");

    let td = TempDir::new("fcpxml");
    let c1 = Clip {
        path: td.0.join("cam A'1.mp4"),
        file_size: 1000,
        duration: 10.0,
        has_video: true,
        has_audio: true,
        width: 1920,
        height: 1080,
        fps: Rational::new_unchecked(30000, 1001),
        timecode_start: 10.0,
        creation_time: None,
        audio_channels: 2,
        codec_name: Some("h264".into()),
    };
    let c2 = Clip {
        path: td.0.join("broll.mp4"),
        file_size: 1000,
        duration: 8.0,
        has_video: true,
        has_audio: false,
        width: 3840,
        height: 2160,
        fps: Rational::new_unchecked(60, 1),
        timecode_start: 0.0,
        creation_time: None,
        audio_channels: 2,
        codec_name: Some("hevc".into()),
    };
    let segs = vec![
        Segment {
            clip_idx: 0,
            src: c1.path.clone(),
            has_audio: true,
            audio_src: None,
            start_f: 30,
            start: 1.001,
            frames: 60,
        },
        Segment {
            clip_idx: 1,
            src: c2.path.clone(),
            has_audio: false,
            audio_src: None,
            start_f: 60,
            start: 1.0,
            frames: 45,
        },
    ];
    let out = td.0.join("test.fcpxml");
    write_fcpxml(
        &segs,
        &[c1, c2],
        &out,
        "mix & match",
        1920,
        1080,
        Rational::new_unchecked(30000, 1001),
    )
    .unwrap();
    let xml = fs::read_to_string(&out).unwrap();
    assert!(xml.contains("<!DOCTYPE fcpxml>"));
    assert!(xml.contains("frameDuration=\"1001/30000s\""));
    assert!(xml.contains("frameDuration=\"1/60s\""));
    assert!(xml.contains("cam%20A%271.mp4"));
    assert!(xml.contains("mix &amp; match"));
    assert!(xml.contains("offset=\"0s\""));
    assert!(xml.contains("offset=\"1001/500s\""));
}

#[test]
fn test_intervals_and_orphan_pruning() {
    assert_eq!(merge(&[(1.0, 2.0), (2.2, 3.0), (5.0, 6.0)], 0.25), vec![(1.0, 3.0), (5.0, 6.0)]);
    assert_eq!(subtract(&[(0.0, 10.0)], &[(2.0, 4.0), (7.0, 8.0)]), vec![(0.0, 2.0), (4.0, 7.0), (8.0, 10.0)]);

    let times = vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];
    let bad = vec![false, false, true, true, true, false, false, false];
    let unset = vec![false, true, true, true, true, true, false, false];
    let runs = bad_runs(&times, &bad, 1.0, 5.0, 1.5, 0.5, Some(&unset));
    assert_eq!(runs, vec![(0.5, 3.5)]);

    // Head kept (4.0s >= 2.5s), middle orphan dropped (1.5s < 2.5s), tail after junk dropped (4.0s < 5.0s)
    let keep = vec![(0.3, 4.3), (5.5, 7.0), (8.0, 11.7)];
    let junk = vec![(4.3, 5.5), (7.0, 8.0)];
    let pruned = prune_orphans(keep, &junk, 12.0, 0.3, 2.5, 5.0);
    assert_eq!(pruned, vec![(0.3, 4.3)]);
}

#[test]
fn test_exact_and_visual_dedup() {
    let tools = ToolPaths::resolve().unwrap();
    let td = TempDir::new("dedup");
    let cancel = AtomicBool::new(false);

    let orig = td.0.join("01_orig.mp4");
    gen_ffmpeg(
        &tools,
        &[
            "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac",
        ],
        &orig,
    );

    // Exact copy
    let exact_copy = td.0.join("02_exact_copy.mp4");
    fs::copy(&orig, &exact_copy).unwrap();

    // Lower-res re-encoded near-duplicate (720p -> 640x360)
    let low_reenc = td.0.join("00_reenc_low.mp4");
    gen_ffmpeg(
        &tools,
        &["-i", orig.to_str().unwrap(), "-vf", "scale=640:360", "-c:v", "libx264", "-crf", "28", "-c:a", "aac"],
        &low_reenc,
    );

    // Distinct clip
    let other = td.0.join("03_other.mp4");
    gen_ffmpeg(
        &tools,
        &[
            "-f", "lavfi", "-i", "mandelbrot=size=1280x720:rate=30", "-t", "3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
        ],
        &other,
    );

    let exact_res = dedup_exact(&[low_reenc.clone(), orig.clone(), exact_copy.clone(), other.clone()]);
    assert_eq!(exact_res.skipped.len(), 1);
    assert_eq!(exact_res.skipped[0].path, exact_copy);
    assert_eq!(exact_res.kept.len(), 3);

    let clips: Vec<Clip> = exact_res
        .kept
        .iter()
        .map(|p| probe(&tools, p, &cancel).unwrap())
        .collect();
    let (vis_kept, vis_skipped) = dedup_visual(&tools, clips, &cancel).unwrap();
    assert_eq!(vis_skipped.len(), 1);
    assert_eq!(vis_skipped[0].path, low_reenc);
    assert_eq!(vis_skipped[0].duplicate_of, orig);
    assert_eq!(vis_kept.len(), 2);
}

#[test]
fn test_visual_detectors_blur_unpurpose_and_shake() {
    let tools = ToolPaths::resolve().unwrap();
    let td = TempDir::new("visual");
    let cancel = AtomicBool::new(false);
    let s = Settings::default();

    // 1. Sharp 3s + strongly blurred 3s + sharp 3s
    let blur_clip_path = td.0.join("blur_mix.mp4");
    gen_ffmpeg(
        &tools,
        &[
            "-f", "lavfi", "-i",
            "testsrc2=size=640x360:rate=24:duration=9,boxblur=luma_radius=12:luma_power=2:enable='between(t,3,6)'",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
        ],
        &blur_clip_path,
    );
    let blur_clip = probe(&tools, &blur_clip_path, &cancel).unwrap();
    let vis_blur = detect_visual_issues(&tools, &blur_clip, &s, &cancel).unwrap();
    assert!(
        !vis_blur.blurs.is_empty(),
        "Expected blurred middle segment to be detected, got: {:?}",
        vis_blur
    );
    assert!(
        vis_blur.blurs.iter().any(|&(a, b)| a <= 3.5 && b >= 5.5),
        "Expected blur interval covering ~3..6s, got: {:?}",
        vis_blur.blurs
    );

    // 2. Overexposed white + finger-over-lens (warm dark red, smooth) + flat grey wall
    let over_path = td.0.join("overexposed.mp4");
    gen_ffmpeg(
        &tools,
        &["-f", "lavfi", "-i", "color=c=#fcfcfc:s=320x180:r=15:d=3", "-c:v", "libx264", "-pix_fmt", "yuv420p"],
        &over_path,
    );
    let over_vis = detect_visual_issues(&tools, &probe(&tools, &over_path, &cancel).unwrap(), &s, &cancel).unwrap();
    assert!(!over_vis.overexposed.is_empty(), "Expected overexposed detection, got: {:?}", over_vis);

    let finger_path = td.0.join("finger.mp4");
    gen_ffmpeg(
        &tools,
        &["-f", "lavfi", "-i", "color=c=#8a2218:s=320x180:r=15:d=3", "-c:v", "libx264", "-pix_fmt", "yuv420p"],
        &finger_path,
    );
    let finger_vis = detect_visual_issues(&tools, &probe(&tools, &finger_path, &cancel).unwrap(), &s, &cancel).unwrap();
    assert!(!finger_vis.finger_covered.is_empty(), "Expected finger-over-lens detection, got: {:?}", finger_vis);

    let flat_path = td.0.join("flat_sky.mp4");
    gen_ffmpeg(
        &tools,
        &["-f", "lavfi", "-i", "color=c=#7da7d9:s=320x180:r=15:d=4", "-c:v", "libx264", "-pix_fmt", "yuv420p"],
        &flat_path,
    );
    let flat_vis = detect_visual_issues(&tools, &probe(&tools, &flat_path, &cancel).unwrap(), &s, &cancel).unwrap();
    assert!(!flat_vis.flat_empty.is_empty(), "Expected flat sky/wall detection, got: {:?}", flat_vis);

    // 3. Shake: 4s steady + 4s chaotic jitter + 4s steady vs 1.5s short whip pan
    let shaky_path = td.0.join("shaky.mp4");
    // Generate high-texture background and shift it smoothly vs chaotically using crop expressions
    gen_ffmpeg(
        &tools,
        &[
            "-f", "lavfi", "-i",
            "mandelbrot=size=640x480:rate=24,crop=320:240:x='160+if(between(t,4,8),40*sin(22*t)+25*cos(35*t),0)':y='120+if(between(t,4,8),35*cos(27*t),0)'",
            "-t", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        ],
        &shaky_path,
    );
    let shaky_vis = detect_visual_issues(&tools, &probe(&tools, &shaky_path, &cancel).unwrap(), &s, &cancel).unwrap();
    assert!(
        shaky_vis.shakes.iter().any(|&(a, b)| a <= 5.0 && b >= 7.5),
        "Expected sustained shake in 4..8s, got: {:?}",
        shaky_vis.shakes
    );

    // Short 1.5s pan must NOT be flagged as sustained shake (>= 3s)
    let short_pan_path = td.0.join("short_pan.mp4");
    gen_ffmpeg(
        &tools,
        &[
            "-f", "lavfi", "-i",
            "mandelbrot=size=640x480:rate=24,crop=320:240:x='160+if(between(t,3,4.5),30*sin(25*t),0)':y='120+if(between(t,3,4.5),25*cos(29*t),0)'",
            "-t", "8", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        ],
        &short_pan_path,
    );
    let pan_vis = detect_visual_issues(&tools, &probe(&tools, &short_pan_path, &cancel).unwrap(), &s, &cancel).unwrap();
    assert!(pan_vis.shakes.is_empty(), "Short 1.5s whip pan should be kept, got: {:?}", pan_vis.shakes);
}

#[test]
fn test_e2e_apostrophe_hevc_dedup_and_report() {
    let tools = ToolPaths::resolve().unwrap();
    let td = TempDir::new("e2e");
    let shoot = td.0.join("Jum'at shooting");
    fs::create_dir_all(&shoot).unwrap();
    let cancel = AtomicBool::new(false);

    // Speech clip with pause in the middle: 1.5s tone + 2.0s silence + 1.5s tone = 5.0s
    let speech = shoot.join("01_bicara.mp4");
    gen_ffmpeg(
        &tools,
        &[
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=5",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=2.0",
            "-f", "lavfi", "-i", "sine=frequency=520:duration=1.5",
            "-filter_complex", "[1:a][2:a][3:a]concat=n=3:v=0:a=1[a]",
            "-map", "0:v", "-map", "[a]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        ],
        &speech,
    );

    // Exact duplicate of speech
    let dup = shoot.join("02_bicara_copy.mp4");
    fs::copy(&speech, &dup).unwrap();

    // Short accidental tap clip (<0.8s)
    let tap = shoot.join("03_tap.mp4");
    gen_ffmpeg(
        &tools,
        &[
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=0.4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
        ],
        &tap,
    );

    let mut settings = Settings::default();
    settings.codec = CodecPreset::Hevc;
    settings.write_fcpxml = true;
    settings.render_video = true;

    let report = run(
        &[shoot.clone()],
        None,
        None,
        &settings,
        &cancel,
        &|_| {},
        &|_, _| {},
    )
    .unwrap();

    assert_eq!(report.duplicates_removed, 1);
    assert!(report.duration_out < 4.0, "Long 2s pause should be trimmed, out={}", report.duration_out);
    assert!(report.bytes_out > 0);

    let mp4 = report.outputs.get("video").expect("mp4 output");
    let fcp = report.outputs.get("fcpxml").expect("fcpxml output");
    let md = report.outputs.get("report").expect("md report");
    assert!(mp4.exists());
    assert!(fcp.exists());
    assert!(md.exists());

    let probed_out = probe(&tools, mp4, &cancel).unwrap();
    assert!(probed_out.has_video);
    assert!(probed_out.has_audio);
    assert_eq!(probed_out.codec_name.as_deref(), Some("hevc"));
    assert_eq!(probed_out.width, 640);
    assert_eq!(probed_out.height, 360);

    let md_text = fs::read_to_string(md).unwrap();
    assert!(md_text.contains("Ukuran Storage:"));
    assert!(md_text.contains("02_bicara_copy.mp4"));

    // Verify classify_and_finalize marks short tap as dropped
    let mut tap_an = ClipAnalysis::new(probe(&tools, &tap, &cancel).unwrap());
    classify_and_finalize(&mut tap_an, &settings);
    assert_eq!(tap_an.kind, ClipKind::Dropped);
}

#[test]
fn test_target_dimensions_matrix() {
    use OrientationPreset as O;
    use ResolutionPreset as R;

    // Landscape 4K source (3840x2160)
    assert_eq!(target_dimensions(3840, 2160, O::Source, R::Source), (3840, 2160));
    assert_eq!(target_dimensions(3840, 2160, O::Horizontal, R::Source), (3840, 2160));
    assert_eq!(target_dimensions(3840, 2160, O::Vertical, R::Source), (2160, 3840));
    assert_eq!(target_dimensions(3840, 2160, O::Square, R::Source), (2160, 2160));

    // Portrait 1080p source (1080x1920)
    assert_eq!(target_dimensions(1080, 1920, O::Source, R::Source), (1080, 1920));
    assert_eq!(target_dimensions(1080, 1920, O::Horizontal, R::Source), (1920, 1080));
    assert_eq!(target_dimensions(1080, 1920, O::Vertical, R::Source), (1080, 1920));
    assert_eq!(target_dimensions(1080, 1920, O::Square, R::Source), (1080, 1080));

    // Explicit resolution tiers
    assert_eq!(target_dimensions(1920, 1080, O::Source, R::P2160), (3840, 2160));
    assert_eq!(target_dimensions(1080, 1920, O::Source, R::P2160), (2160, 3840));
    assert_eq!(target_dimensions(1080, 1920, O::Horizontal, R::P2160), (3840, 2160));
    assert_eq!(target_dimensions(3840, 2160, O::Vertical, R::P2160), (2160, 3840));
    assert_eq!(target_dimensions(3840, 2160, O::Square, R::P2160), (2160, 2160));

    assert_eq!(target_dimensions(3840, 2160, O::Source, R::P1080), (1920, 1080));
    assert_eq!(target_dimensions(1080, 1920, O::Source, R::P1080), (1080, 1920));
    assert_eq!(target_dimensions(1080, 1920, O::Horizontal, R::P1080), (1920, 1080));
    assert_eq!(target_dimensions(1920, 1080, O::Vertical, R::P1080), (1080, 1920));
    assert_eq!(target_dimensions(1920, 1080, O::Square, R::P1080), (1080, 1080));

    assert_eq!(target_dimensions(3840, 2160, O::Source, R::P720), (1280, 720));
    assert_eq!(target_dimensions(1080, 1920, O::Source, R::P720), (720, 1280));
    assert_eq!(target_dimensions(1080, 1920, O::Horizontal, R::P720), (1280, 720));
    assert_eq!(target_dimensions(1920, 1080, O::Vertical, R::P720), (720, 1280));
    assert_eq!(target_dimensions(1920, 1080, O::Square, R::P720), (720, 720));
}

#[test]
fn test_gemini_parser_and_lang_mapping() {
    assert_eq!(
        map_language_codes(Some("id,ar")),
        Some(vec!["id-ID".to_string(), "ar-SA".to_string()])
    );
    assert_eq!(map_language_codes(Some("auto")), None);

    let payload = serde_json::json!({
        "outputs": [{
            "type": "text",
            "text": "Assalamualaikum semua. Waalaikumsalam.",
            "annotations": [
                {"type": "word_info", "text": "Assalamualaikum", "start_offset": "0.100s", "end_offset": "0.600s", "speaker": "spk_1"},
                {"type": "word_info", "text": "semua.", "start_offset": "0.650s", "end_offset": "1.100s", "speaker": "spk_1"},
                {"type": "word_info", "text": "Waalaikumsalam.", "start_offset": "1.400s", "end_offset": "2.000s", "speaker": "spk_2"}
            ]
        }]
    });
    let words = parse_gemini_interaction(&payload);
    assert_eq!(words.len(), 3);
    assert_eq!(words[0].speaker.as_deref(), Some("spk_1"));
    assert_eq!(words[2].speaker.as_deref(), Some("spk_2"));
    assert!((words[0].start - 0.1).abs() < 1e-6);

    let fallback_payload = serde_json::json!({
        "transcription_metadata": {
            "word_info": [
                {"word": "Halo", "start_offset": "0.2s", "end_offset": "0.5s"}
            ]
        }
    });
    let fw = parse_gemini_interaction(&fallback_payload);
    assert_eq!(fw.len(), 1);
    assert_eq!(fw[0].text, "Halo");

    let mut s = Settings::default();
    s.gemini_api_key = Some("secret-do-not-leak".to_string());
    let serialized = serde_json::to_string(&s).unwrap();
    assert!(!serialized.contains("secret-do-not-leak"));
    assert!(!serialized.contains("gemini_api_key"));
}

#[test]
fn test_speech_fillers_retakes_srt_and_shotlist() {
    let s = Settings::default();
    let mut words = vec![
        Word { start: 0.1, end: 0.4, text: "Oke".into(), speaker: Some("spk_1".into()), status: WordStatus::Keep, audio_rescued: false },
        Word { start: 0.4, end: 0.8, text: "siap.".into(), speaker: Some("spk_1".into()), status: WordStatus::Keep, audio_rescued: false },
        Word { start: 1.5, end: 1.9, text: "eee".into(), speaker: Some("spk_1".into()), status: WordStatus::Keep, audio_rescued: false },
        Word { start: 2.0, end: 2.4, text: "Halo".into(), speaker: Some("spk_1".into()), status: WordStatus::Keep, audio_rescued: false },
        Word { start: 2.4, end: 2.8, text: "nama".into(), speaker: Some("spk_1".into()), status: WordStatus::Keep, audio_rescued: false },
        Word { start: 2.8, end: 3.2, text: "saya".into(), speaker: Some("spk_1".into()), status: WordStatus::Keep, audio_rescued: false },
        Word { start: 4.2, end: 4.6, text: "Halo".into(), speaker: Some("spk_1".into()), status: WordStatus::Keep, audio_rescued: false },
        Word { start: 4.6, end: 5.0, text: "nama".into(), speaker: Some("spk_1".into()), status: WordStatus::Keep, audio_rescued: false },
        Word { start: 5.0, end: 5.4, text: "saya".into(), speaker: Some("spk_1".into()), status: WordStatus::Keep, audio_rescued: false },
        Word { start: 5.4, end: 5.9, text: "Budi.".into(), speaker: Some("spk_1".into()), status: WordStatus::Keep, audio_rescued: false },
        Word { start: 7.0, end: 7.5, text: "Terima".into(), speaker: Some("spk_2".into()), status: WordStatus::Keep, audio_rescued: false },
        Word { start: 7.5, end: 8.1, text: "kasih.".into(), speaker: Some("spk_2".into()), status: WordStatus::Keep, audio_rescued: false },
        Word { start: 10.2, end: 10.5, text: "ghost".into(), speaker: None, status: WordStatus::Keep, audio_rescued: false },
    ];
    refine_words(&mut words, &[(9.5, 11.5)]);
    assert_eq!(words.last().unwrap().status, WordStatus::Hallucination);
    mark_fillers(&mut words, true, false);
    assert_eq!(words[2].status, WordStatus::Filler);

    let clip = Clip {
        path: PathBuf::from("/tmp/interview.mp4"),
        file_size: 5000,
        duration: 12.0,
        has_video: true,
        has_audio: true,
        width: 1920,
        height: 1080,
        fps: Rational::from_int(30),
        timecode_start: 0.0,
        creation_time: None,
        audio_channels: 2,
        codec_name: Some("h264".into()),
    };
    let mut an = ClipAnalysis::new(clip);
    an.words = words;
    let mut analyses = vec![an];
    let retakes = mark_retakes(&mut analyses, &s);
    assert_eq!(retakes.len(), 1);
    assert_eq!(retakes[0].dropped, "Halo nama saya");
    assert_eq!(analyses[0].words[0].status, WordStatus::Keep);
    assert_eq!(analyses[0].words[1].status, WordStatus::Keep);

    let keep = speech_keep(&analyses[0].words, 12.0, &s);
    assert_eq!(keep.len(), 3);

    let fps = Rational::from_int(30);
    let segs: Vec<Segment> = keep
        .iter()
        .map(|&(a, b)| {
            let sf = fps.mul_round(a);
            let st = sf as f64 / fps.as_f64();
            let frames = ((b - st) * fps.as_f64()).floor() as i64;
            Segment {
                clip_idx: 0,
                src: analyses[0].clip.path.clone(),
                has_audio: true,
                audio_src: None,
                start_f: sf,
                start: st,
                frames,
            }
        })
        .collect();

    let td = TempDir::new("srt_sl");
    let srt_path = td.0.join("out.srt");
    let (written_srt, cues) = write_srt(&segs, &analyses, fps, &srt_path).unwrap().unwrap();
    let srt_txt = fs::read_to_string(written_srt).unwrap();
    assert!(srt_txt.contains("[Speaker 1] Oke siap."));
    assert!(srt_txt.contains("[Speaker 2] Terima kasih."));
    assert_eq!(cues.len(), 3);

    let mut outs = BTreeMap::new();
    outs.insert("video".to_string(), td.0.join("out_roughcut.mp4"));
    outs.insert("srt".to_string(), srt_path);
    let fmt = FormatInfo {
        width: 1920,
        height: 1080,
        fps: 30.0,
        encoder: "hevc_videotoolbox".into(),
        orientation: "source".into(),
    };
    let summary = ShotlistSummary {
        duration_in: 12.0,
        duration_out: 4.0,
        saved_pct: 66.7,
        bytes_in: 5000,
        bytes_out: 2000,
        bytes_saved_pct: 60.0,
        duplicates_removed: 0,
    };
    let (sl_json, sl_md) = write_shotlist(
        &segs,
        &analyses,
        fps,
        &cues,
        &td.0,
        "out",
        &fmt,
        &summary,
        &outs,
    )
    .unwrap();
    let sl_val: serde_json::Value = serde_json::from_str(&fs::read_to_string(sl_json).unwrap()).unwrap();
    assert_eq!(sl_val["shots"].as_array().unwrap().len(), 3);
    assert_eq!(sl_val["shots"][0]["srt_cues"], serde_json::json!([1]));
    assert_eq!(sl_val["shots"][2]["srt_cues"], serde_json::json!([3]));
    assert_eq!(sl_val["script_blocks"].as_array().unwrap().len(), 2);
    assert!(fs::read_to_string(sl_md).unwrap().contains("S001"));
}

#[test]
fn test_denoise_with_deep_filter() {
    let tools = ToolPaths::resolve().unwrap();
    if tools.deep_filter.is_none() && std::env::var("CI").is_err() {
        eprintln!("skipping test_denoise_with_deep_filter: deep-filter not found (run ./scripts/fetch-ffmpeg.sh)");
        return;
    }
    assert!(tools.deep_filter.is_some(), "deep-filter sidecar must be available");
    let td = TempDir::new("denoise");
    let cancel = AtomicBool::new(false);
    let clip_path = td.0.join("noisy.mp4");
    gen_ffmpeg(
        &tools,
        &[
            "-f", "lavfi", "-i", "testsrc=size=320x180:rate=15:duration=2",
            "-f", "lavfi", "-i", "anoisesrc=d=2:a=0.2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        ],
        &clip_path,
    );
    let cache = td.0.join(".cache");
    let out1 = denoise_clip(&tools, &clip_path, &cache, &cancel).unwrap();
    assert!(out1.is_file() && fs::metadata(&out1).unwrap().len() > 10_000);
    let out2 = denoise_clip(&tools, &clip_path, &cache, &cancel).unwrap();
    assert_eq!(out1, out2);
}

#[test]
fn test_gemini_silence_check_does_not_skip_noisy_room() {
    let noisy = Clip {
        path: PathBuf::from("/tmp/seminar.mp4"),
        file_size: 1000,
        duration: 66.2,
        has_video: true,
        has_audio: true,
        width: 2160,
        height: 3840,
        fps: Rational::new_unchecked(30000, 1001),
        timecode_start: 0.0,
        creation_time: None,
        audio_channels: 2,
        codec_name: Some("hevc".into()),
    };
    assert!(should_transcribe_gemini(&noisy, &[]));

    let silent = Clip {
        duration: 5.0,
        ..noisy.clone()
    };
    assert!(!should_transcribe_gemini(&silent, &[(0.0, 5.0)]));

    let no_audio = Clip {
        has_audio: false,
        ..silent
    };
    assert!(!should_transcribe_gemini(&no_audio, &[]));
}

#[test]
fn test_fcpxml_asset_duration_epsilon_rounding() {
    let td = TempDir::new("fcpxml_eps");
    let fps = Rational::from_int(25);
    let clip = Clip {
        path: td.0.join("C0062.MP4"),
        file_size: 1000,
        duration: 17.761, // 444.025 frames at 25 fps -> must stay 444/25s, not 445/25s
        has_video: true,
        has_audio: true,
        width: 1920,
        height: 1080,
        fps,
        timecode_start: 0.0,
        creation_time: None,
        audio_channels: 2,
        codec_name: Some("h264".into()),
    };
    let seg = roughcut_core::render::Segment {
        clip_idx: 0,
        src: clip.path.clone(),
        has_audio: true,
        audio_src: None,
        start_f: 0,
        start: 0.0,
        frames: 444,
    };
    let out = td.0.join("eps.fcpxml");
    write_fcpxml(&[seg], &[clip], &out, "eps", 1920, 1080, fps).unwrap();
    let xml = fs::read_to_string(&out).unwrap();
    assert!(xml.contains("duration=\"444/25s\""), "expected 444/25s in:\n{xml}");
    assert!(!xml.contains("duration=\"445/25s\""), "unexpected +1 frame in:\n{xml}");
}
