//! Pipeline orchestrator v2: collect -> dedup -> probe -> denoise -> detect -> gemini -> decide -> render/srt/shotlist/fcpxml -> report.

use crate::analyze::{
    classify_and_finalize, detect_silence_black, detect_visual_issues, speech_regions,
    ClipAnalysis, ClipKind, OrientationPreset, ResolutionPreset, Settings, TranscribeEngine,
};
use crate::dedup::{dedup_exact, dedup_visual, SkippedDuplicate};
use crate::denoise::{denoise_clip, DenoiseError};
use crate::export::write_fcpxml;
use crate::ffmpeg::{ToolError, ToolPaths};
use crate::gemini::{transcribe_gemini, GeminiError};
use crate::probe::{collect_inputs, probe, sort_clips, Clip, ProbeError};
use crate::render::{pick_encoder, render, RenderError, Segment};
use crate::report::{build_clip_report, fmt_bytes, render_markdown, FormatInfo, PipelineReport};
use crate::shotlist::{write_shotlist, ShotlistSummary};
use crate::speech::{fill_uncovered_speech, mark_fillers, mark_retakes, refine_words, WordStatus};
use crate::srt::{write_srt, SrtCue};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Mutex;
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("Tidak ada file video di input.")]
    NoInputFiles,
    #[error("Semua klip terbuang — cek setting atau file input.")]
    AllDropped,
    #[error("Semua segmen terbuang — cek setting atau file input.")]
    NoSegments,
    #[error(transparent)]
    Tool(#[from] ToolError),
    #[error(transparent)]
    Probe(#[from] ProbeError),
    #[error(transparent)]
    Denoise(#[from] DenoiseError),
    #[error(transparent)]
    Gemini(#[from] GeminiError),
    #[error(transparent)]
    Render(#[from] RenderError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

struct ProgressTracker<'a> {
    state: Mutex<(f64, String)>,
    cb: &'a (dyn Fn(f64, &str) + Sync),
}

impl<'a> ProgressTracker<'a> {
    fn new(cb: &'a (dyn Fn(f64, &str) + Sync)) -> Self {
        Self {
            state: Mutex::new((-1.0, String::new())),
            cb,
        }
    }

    fn update(&self, frac: f64, msg: &str) {
        let mut st = self.state.lock().unwrap();
        let clamped = frac.clamp(0.0, 1.0).max(st.0);
        if clamped - st.0 < 0.005 && msg == st.1 && clamped < 1.0 {
            return;
        }
        st.0 = clamped;
        st.1 = msg.to_string();
        (self.cb)(clamped, msg);
    }
}

pub fn target_dimensions(
    ref_w: i32,
    ref_h: i32,
    orient: OrientationPreset,
    res: ResolutionPreset,
) -> (i32, i32) {
    let ref_w = ref_w.max(2);
    let ref_h = ref_h.max(2);
    let min_side = ref_w.min(ref_h);
    let is_landscape = ref_w >= ref_h;

    let (w, h) = match res {
        ResolutionPreset::Source => match orient {
            OrientationPreset::Source => (ref_w, ref_h),
            OrientationPreset::Horizontal => {
                if is_landscape {
                    (ref_w, ref_h)
                } else {
                    (((min_side as f64 * 16.0 / 9.0).round() as i32), min_side)
                }
            }
            OrientationPreset::Vertical => {
                if !is_landscape {
                    (ref_w, ref_h)
                } else {
                    (min_side, ((min_side as f64 * 16.0 / 9.0).round() as i32))
                }
            }
            OrientationPreset::Square => (min_side, min_side),
        },
        ResolutionPreset::P2160 => match orient {
            OrientationPreset::Source => {
                if is_landscape { (3840, 2160) } else { (2160, 3840) }
            }
            OrientationPreset::Horizontal => (3840, 2160),
            OrientationPreset::Vertical => (2160, 3840),
            OrientationPreset::Square => (2160, 2160),
        },
        ResolutionPreset::P1080 => match orient {
            OrientationPreset::Source => {
                if is_landscape { (1920, 1080) } else { (1080, 1920) }
            }
            OrientationPreset::Horizontal => (1920, 1080),
            OrientationPreset::Vertical => (1080, 1920),
            OrientationPreset::Square => (1080, 1080),
        },
        ResolutionPreset::P720 => match orient {
            OrientationPreset::Source => {
                if is_landscape { (1280, 720) } else { (720, 1280) }
            }
            OrientationPreset::Horizontal => (1280, 720),
            OrientationPreset::Vertical => (720, 1280),
            OrientationPreset::Square => (720, 720),
        },
    };
    ((w - (w % 2)).max(2), (h - (h % 2)).max(2))
}

fn orientation_str(o: OrientationPreset) -> &'static str {
    match o {
        OrientationPreset::Source => "source",
        OrientationPreset::Horizontal => "horizontal",
        OrientationPreset::Vertical => "vertical",
        OrientationPreset::Square => "square",
    }
}

pub fn should_transcribe_gemini(clip: &Clip, silences: &[(f64, f64)]) -> bool {
    if !clip.has_audio {
        return false;
    }
    let total_silence: f64 = silences.iter().map(|&(a, b)| b - a).sum();
    let is_completely_silent = total_silence >= (clip.duration - 0.15).max(0.0);
    !is_completely_silent
}

pub fn run(
    inputs: &[PathBuf],
    output_dir: Option<&Path>,
    name: Option<&str>,
    settings: &Settings,
    cancel: &AtomicBool,
    on_log: &(dyn Fn(&str) + Sync),
    on_progress: &(dyn Fn(f64, &str) + Sync),
) -> Result<PipelineReport, PipelineError> {
    let t0 = Instant::now();
    let tools = ToolPaths::resolve()?;
    if settings.denoise && tools.deep_filter.is_none() {
        return Err(DenoiseError::NotAvailable.into());
    }

    let tracker = ProgressTracker::new(on_progress);
    tracker.update(0.0, "Membaca file input");

    let mut raw_files = collect_inputs(inputs)?;
    if raw_files.is_empty() {
        return Err(PipelineError::NoInputFiles);
    }
    raw_files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

    let first_input = &inputs[0];
    let out_dir = if let Some(od) = output_dir {
        od.to_path_buf()
    } else if first_input.is_dir() {
        first_input.join("roughcut")
    } else {
        raw_files[0]
            .parent()
            .unwrap_or(Path::new("."))
            .join("roughcut")
    };
    fs::create_dir_all(&out_dir)?;
    let cache_dir = out_dir.join(".cache");

    let out_name = name.map(String::from).unwrap_or_else(|| {
        if first_input.is_dir() {
            fs::canonicalize(first_input)
                .unwrap_or_else(|_| first_input.to_path_buf())
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("roughcut")
                .to_string()
        } else {
            raw_files[0]
                .file_stem()
                .and_then(|n| n.to_str())
                .unwrap_or("roughcut")
                .to_string()
        }
    });

    let total_input_bytes: u64 = raw_files
        .iter()
        .map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .sum();

    let mut duplicates: Vec<SkippedDuplicate> = Vec::new();
    let files_after_exact = if settings.dedup {
        tracker.update(0.02, "Mengecek file duplikat");
        let res = dedup_exact(&raw_files);
        for d in &res.skipped {
            on_log(&format!(
                "Duplikat persis dibuang: {} (sama dengan {})",
                d.path.file_name().and_then(|n| n.to_str()).unwrap_or(""),
                d.duplicate_of.file_name().and_then(|n| n.to_str()).unwrap_or("")
            ));
        }
        duplicates.extend(res.skipped);
        res.kept
    } else {
        raw_files
    };

    tracker.update(0.05, "Membaca metadata klip");
    let mut clips = Vec::with_capacity(files_after_exact.len());
    for f in &files_after_exact {
        clips.push(probe(&tools, f, cancel)?);
    }
    sort_clips(&mut clips, settings.sort);

    if settings.dedup && settings.dedup_visual && clips.len() > 1 {
        tracker.update(0.08, "Mengecek duplikat visual");
        let (kept_clips, vis_dups) = dedup_visual(&tools, clips, cancel)?;
        for d in &vis_dups {
            on_log(&format!(
                "Duplikat visual dibuang: {} (sama dengan {})",
                d.path.file_name().and_then(|n| n.to_str()).unwrap_or(""),
                d.duplicate_of.file_name().and_then(|n| n.to_str()).unwrap_or("")
            ));
        }
        duplicates.extend(vis_dups);
        clips = kept_clips;
    }

    let engine_label = match settings.engine {
        TranscribeEngine::Gemini => "gemini",
        TranscribeEngine::Silence => "silence",
        TranscribeEngine::Stockshot => "stockshot",
    };

    on_log(&format!(
        "{} klip diproses ({} duplikat dibuang), engine={}, total input {}, output={}",
        clips.len(),
        duplicates.len(),
        engine_label,
        fmt_bytes(total_input_bytes),
        out_dir.display()
    ));

    let ana_start = 0.10;
    let ana_end = if settings.render_video { 0.58 } else { 0.94 };
    let total_dur: f64 = clips.iter().map(|c| c.duration.max(0.1)).sum();
    let mut done_dur = 0.0f64;

    let mut clean_audio: HashMap<usize, PathBuf> = HashMap::new();
    let mut analyses = Vec::with_capacity(clips.len());

    for (idx, clip) in clips.iter().enumerate() {
        let i = idx + 1;
        let base = ana_start + (ana_end - ana_start) * done_dur / total_dur.max(0.1);
        let span = (ana_end - ana_start) * clip.duration.max(0.1) / total_dur.max(0.1);
        done_dur += clip.duration.max(0.1);

        let fname = clip
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("clip");
        on_log(&format!("[{i}/{}] {fname} ({:.1}s)", clips.len(), clip.duration));

        let mut an = ClipAnalysis::new(clip.clone());
        if clip.duration < settings.min_clip || !clip.has_video {
            an.kind = ClipKind::Dropped;
            an.note = if clip.has_video {
                "klip terlalu pendek (< 0,8 dtk)".to_string()
            } else {
                "tidak ada video".to_string()
            };
            analyses.push(an);
            continue;
        }

        if settings.denoise && clip.has_audio {
            tracker.update(base, &format!("Bersihkan noise {i}/{}: {fname}", clips.len()));
            let denoised = denoise_clip(&tools, &clip.path, &cache_dir, cancel)?;
            on_log(&format!("  denoise: {fname}"));
            clean_audio.insert(idx, denoised);
        }

        let audio_src = clean_audio.get(&idx).map(|p| p.as_path());
        if settings.engine != TranscribeEngine::Stockshot || settings.remove_black {
            tracker.update(
                base + 0.10 * span,
                &format!(
                    "{} {i}/{}: {fname}",
                    if settings.engine == TranscribeEngine::Stockshot {
                        "Analisis layar blank"
                    } else {
                        "Analisis audio/blank"
                    },
                    clips.len()
                ),
            );
            let (silences, blacks) = detect_silence_black(&tools, clip, settings, audio_src, cancel)?;
            an.silences = silences;
            an.blacks = blacks;
        }

        if settings.engine == TranscribeEngine::Gemini && should_transcribe_gemini(clip, &an.silences) {
            tracker.update(
                base + 0.25 * span,
                &format!("Transkrip Gemini {i}/{}: {fname}", clips.len()),
            );
            let src_for_asr = audio_src.unwrap_or(&clip.path);
            let mut words = transcribe_gemini(
                &tools,
                src_for_asr,
                clip.duration,
                Some(&settings.lang),
                settings.gemini_api_key.as_deref(),
                settings.diarize,
                &cache_dir,
                cancel,
                &|x| {
                    tracker.update(
                        base + span * (0.25 + 0.45 * x),
                        &format!("Transkrip Gemini {i}/{}: {fname}", clips.len()),
                    );
                },
            )?;
            refine_words(&mut words, &an.silences);
            mark_fillers(&mut words, settings.remove_fillers, settings.remove_stutter);
            an.words = words;
            if settings.sentence_aware && an.words.iter().any(|w| w.status == WordStatus::Keep) {
                let rescued = fill_uncovered_speech(&mut an, settings, 1.5);
                if rescued > 0 {
                    an.note = format!("{rescued} bagian suara tak terbaca tetap dipertahankan");
                }
            }
        }

        let has_kept_words = an.words.iter().any(|w| w.status == WordStatus::Keep);
        let looks_speech = has_kept_words
            || (settings.engine == TranscribeEngine::Silence && !speech_regions(&an, settings).is_empty());

        if !looks_speech {
            tracker.update(
                base + 0.72 * span,
                &format!("Cek blur/goyang/unpurpose {i}/{}: {fname}", clips.len()),
            );
            an.visual = detect_visual_issues(&tools, clip, settings, cancel)?;
        } else if settings.remove_unpurpose || settings.write_shotlist {
            tracker.update(
                base + 0.72 * span,
                &format!("Cek shot gagal {i}/{}: {fname}", clips.len()),
            );
            let mut s_vis = settings.clone();
            s_vis.remove_shaky = false;
            an.visual = detect_visual_issues(&tools, clip, &s_vis, cancel)?;
        }

        analyses.push(an);
        tracker.update(base + span, &format!("Selesai analisis {i}/{}: {fname}", clips.len()));
    }

    tracker.update(ana_end, "Menyusun potongan");
    let retakes = if settings.engine == TranscribeEngine::Gemini {
        mark_retakes(&mut analyses, settings)
    } else {
        Vec::new()
    };

    for an in &mut analyses {
        if an.kind != ClipKind::Dropped {
            classify_and_finalize(an, settings);
        }
    }

    let live: Vec<&ClipAnalysis> = analyses
        .iter()
        .filter(|a| a.kind != ClipKind::Dropped)
        .collect();
    if live.is_empty() {
        return Err(PipelineError::AllDropped);
    }

    let ref_clip = live
        .iter()
        .find(|a| a.kind == ClipKind::Speech)
        .map(|a| &a.clip)
        .unwrap_or(&live[0].clip);
    let (w, h) = target_dimensions(
        ref_clip.width,
        ref_clip.height,
        settings.orientation,
        settings.resolution,
    );
    let fps = ref_clip.fps;

    let mut segments = Vec::new();
    for (ci, an) in analyses.iter().enumerate() {
        if an.kind == ClipKind::Dropped {
            continue;
        }
        let has_asr_words = an.words.iter().any(|w| w.status == WordStatus::Keep);
        let min_seg = if an.kind == ClipKind::Speech && has_asr_words {
            settings.min_segment.min(0.20)
        } else {
            settings.min_segment
        };
        let min_frames = if settings.engine == TranscribeEngine::Stockshot {
            1i64.max((settings.broll_orphan.max(min_seg) * fps.as_f64()).floor() as i64)
        } else {
            1i64.max((min_seg * fps.as_f64()).floor() as i64)
        };

        for &(a, b) in &an.keep {
            let sf = fps.mul_round(a);
            let start_sec = sf as f64 / fps.as_f64();
            let n = ((b - start_sec) * fps.as_f64()).floor() as i64;
            let max_n = ((an.clip.duration - start_sec) * fps.as_f64()).floor() as i64;
            let frames = n.min(max_n);
            if frames < min_frames {
                continue;
            }
            segments.push(Segment {
                clip_idx: ci,
                src: an.clip.path.clone(),
                has_audio: an.clip.has_audio,
                audio_src: clean_audio.get(&ci).cloned(),
                start_f: sf,
                start: start_sec,
                frames,
            });
        }
    }

    if segments.is_empty() {
        return Err(PipelineError::NoSegments);
    }

    let total_in_dur: f64 = clips.iter().map(|c| c.duration).sum::<f64>()
        + duplicates
            .iter()
            .filter_map(|d| probe(&tools, &d.path, cancel).ok().map(|c| c.duration))
            .sum::<f64>();
    let total_out_dur: f64 = segments.iter().map(|s| s.frames as f64 / fps.as_f64()).sum();

    let mut outputs: BTreeMap<String, PathBuf> = BTreeMap::new();
    tracker.update(ana_end, "Menulis timeline, subtitle & shotlist");

    if settings.write_fcpxml {
        let fcp_path = out_dir.join(format!("{out_name}_roughcut.fcpxml"));
        write_fcpxml(&segments, &clips, &fcp_path, &format!("{out_name} roughcut"), w, h, fps)?;
        outputs.insert("fcpxml".to_string(), fcp_path);
    }

    let mut srt_cues: Vec<SrtCue> = Vec::new();
    if settings.write_srt {
        let srt_path = out_dir.join(format!("{out_name}_roughcut.srt"));
        if let Some((p, cues)) = write_srt(&segments, &analyses, fps, &srt_path)? {
            outputs.insert("srt".to_string(), p);
            srt_cues = cues;
        }
    }

    let mut encoder_label = pick_encoder(&tools, settings.codec, cancel)?.label().to_string();
    let mut bytes_out = 0u64;
    if settings.render_video {
        let mp4_path = out_dir.join(format!("{out_name}_roughcut.mp4"));
        let (rendered, used_enc) = render(
            &tools,
            &segments,
            &mp4_path,
            w,
            h,
            fps,
            settings.codec,
            settings.loudnorm,
            settings.fit,
            cancel,
            on_log,
            &|frac, msg| {
                tracker.update(ana_end + (0.98 - ana_end) * frac, msg);
            },
        )?;
        encoder_label = used_enc.label().to_string();
        bytes_out = fs::metadata(&rendered).map(|m| m.len()).unwrap_or(0);
        outputs.insert("video".to_string(), rendered);
    }

    let dur_saved_pct = if total_in_dur > 0.0 {
        ((1.0 - total_out_dur / total_in_dur) * 1000.0).round() / 10.0
    } else {
        0.0
    };
    let bytes_saved_pct = if total_input_bytes > 0 && bytes_out > 0 {
        ((1.0 - bytes_out as f64 / total_input_bytes as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };

    let fmt_info = FormatInfo {
        width: w,
        height: h,
        fps: fps.as_f64(),
        encoder: encoder_label,
        orientation: orientation_str(settings.orientation).to_string(),
    };

    if settings.write_shotlist {
        let summary = ShotlistSummary {
            duration_in: (total_in_dur * 100.0).round() / 100.0,
            duration_out: (total_out_dur * 100.0).round() / 100.0,
            saved_pct: dur_saved_pct,
            bytes_in: total_input_bytes,
            bytes_out,
            bytes_saved_pct,
            duplicates_removed: duplicates.len(),
        };
        let (sl_json, sl_md) = write_shotlist(
            &segments,
            &analyses,
            fps,
            &srt_cues,
            &out_dir,
            &out_name,
            &fmt_info,
            &summary,
            &outputs,
        )?;
        outputs.insert("shotlist_json".to_string(), sl_json);
        outputs.insert("shotlist_md".to_string(), sl_md);
    }

    let json_path = out_dir.join(format!("{out_name}_report.json"));
    let md_path = out_dir.join(format!("{out_name}_report.md"));
    outputs.insert("report".to_string(), md_path.clone());

    let report = PipelineReport {
        version: "2.1.0",
        name: out_name,
        engine: engine_label.to_string(),
        output_dir: out_dir,
        format: fmt_info,
        duration_in: (total_in_dur * 100.0).round() / 100.0,
        duration_out: (total_out_dur * 100.0).round() / 100.0,
        duration_saved_pct: dur_saved_pct,
        bytes_in: total_input_bytes,
        bytes_out,
        bytes_saved_pct,
        duplicates_removed: duplicates.len(),
        duplicates,
        retakes,
        segments: segments.len(),
        outputs,
        settings: settings.clone(),
        elapsed_s: (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        clips: analyses.iter().map(build_clip_report).collect(),
    };

    fs::write(&json_path, serde_json::to_string_pretty(&report).unwrap_or_default())?;
    fs::write(&md_path, render_markdown(&report))?;

    tracker.update(1.0, "Selesai");
    if bytes_out > 0 {
        on_log(&format!(
            "Selesai: durasi {:.1}s -> {:.1}s (hemat {:.1}%), ukuran {} -> {} (hemat {:.1}%) dalam {:.1}s",
            total_in_dur,
            total_out_dur,
            dur_saved_pct,
            fmt_bytes(total_input_bytes),
            fmt_bytes(bytes_out),
            bytes_saved_pct,
            report.elapsed_s
        ));
    } else {
        on_log(&format!(
            "Selesai: durasi {:.1}s -> {:.1}s (hemat {:.1}%) dalam {:.1}s",
            total_in_dur, total_out_dur, dur_saved_pct, report.elapsed_s
        ));
    }

    Ok(report)
}
