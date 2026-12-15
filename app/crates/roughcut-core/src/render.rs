//! Render kept segments into one high-quality storage-efficient MP4 via ffmpeg.

use crate::analyze::{CodecPreset, FitMode};
use crate::ffmpeg::{run_cancellable, ToolError, ToolPaths};
use crate::rational::Rational;
use rayon::prelude::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("Tidak ada segmen untuk dirender.")]
    NoSegments,
    #[error("ffmpeg gagal pada segmen {clip} @ {start:.2}s:\n{stderr}")]
    Segment {
        clip: String,
        start: f64,
        stderr: String,
    },
    #[error("ffmpeg concat gagal:\n{0}")]
    Concat(String),
    #[error(transparent)]
    Tool(#[from] ToolError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone)]
pub struct Segment {
    pub clip_idx: usize,
    pub src: PathBuf,
    pub has_audio: bool,
    pub audio_src: Option<PathBuf>,
    pub start_f: i64,
    pub start: f64,
    pub frames: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoEncoder {
    HevcVideoToolbox,
    LibX265,
    H264VideoToolbox,
    LibX264,
    Mpeg4,
}

impl VideoEncoder {
    pub fn label(self) -> &'static str {
        match self {
            Self::HevcVideoToolbox => "hevc_videotoolbox",
            Self::LibX265 => "libx265",
            Self::H264VideoToolbox => "h264_videotoolbox",
            Self::LibX264 => "libx264",
            Self::Mpeg4 => "mpeg4",
        }
    }

    pub fn is_hevc(self) -> bool {
        matches!(self, Self::HevcVideoToolbox | Self::LibX265)
    }

    pub fn is_hw(self) -> bool {
        matches!(self, Self::HevcVideoToolbox | Self::H264VideoToolbox)
    }

    pub fn software_fallback(self) -> Option<Self> {
        match self {
            Self::HevcVideoToolbox => Some(Self::LibX265),
            Self::H264VideoToolbox => Some(Self::LibX264),
            _ => None,
        }
    }
}

pub fn query_available_encoders(tools: &ToolPaths, cancel: &AtomicBool) -> Result<String, ToolError> {
    let mut cmd = Command::new(&tools.ffmpeg);
    cmd.args(["-hide_banner", "-encoders"]);
    let out = run_cancellable(cmd, "ffmpeg", cancel)?;
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

pub fn pick_encoder(tools: &ToolPaths, preset: CodecPreset, cancel: &AtomicBool) -> Result<VideoEncoder, ToolError> {
    let encs = query_available_encoders(tools, cancel)?;
    let is_mac = cfg!(target_os = "macos");
    Ok(match preset {
        CodecPreset::Hevc => {
            if is_mac && encs.contains("hevc_videotoolbox") {
                VideoEncoder::HevcVideoToolbox
            } else if encs.contains("libx265") {
                VideoEncoder::LibX265
            } else if is_mac && encs.contains("h264_videotoolbox") {
                VideoEncoder::H264VideoToolbox
            } else if encs.contains("libx264") {
                VideoEncoder::LibX264
            } else {
                VideoEncoder::Mpeg4
            }
        }
        CodecPreset::H264 => {
            if is_mac && encs.contains("h264_videotoolbox") {
                VideoEncoder::H264VideoToolbox
            } else if encs.contains("libx264") {
                VideoEncoder::LibX264
            } else {
                VideoEncoder::Mpeg4
            }
        }
    })
}

fn venc_args(enc: VideoEncoder) -> Vec<String> {
    let is_mac = cfg!(target_os = "macos");
    match enc {
        VideoEncoder::HevcVideoToolbox => vec![
            "-c:v", "hevc_videotoolbox",
            "-q:v", "65",
            "-profile:v", "main",
            "-tag:v", "hvc1",
            "-allow_sw", "1",
        ],
        VideoEncoder::LibX265 => vec![
            "-c:v", "libx265",
            "-preset", if is_mac { "medium" } else { "fast" },
            "-crf", "21",
            "-tag:v", "hvc1",
            "-x265-params", "log-level=error",
        ],
        VideoEncoder::H264VideoToolbox => vec![
            "-c:v", "h264_videotoolbox",
            "-q:v", "68",
            "-profile:v", "high",
            "-allow_sw", "1",
        ],
        VideoEncoder::LibX264 => vec![
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "19",
            "-threads", "2",
        ],
        VideoEncoder::Mpeg4 => vec!["-c:v", "mpeg4", "-q:v", "2"],
    }
    .into_iter()
    .map(String::from)
    .collect()
}

fn build_segment_cmd(
    tools: &ToolPaths,
    seg: &Segment,
    dst: &Path,
    w: i32,
    h: i32,
    fps: Rational,
    enc: VideoEncoder,
    fit: FitMode,
) -> Command {
    let n = seg.frames;
    let d = n as f64 / fps.as_f64();
    let fade = (d / 4.0).min(0.012);

    // Software decode on seeked inputs (no -hwaccel videotoolbox) avoids VideoToolbox seek glitches.
    let mut cmd = Command::new(&tools.ffmpeg);
    cmd.args([
        "-y",
        "-v",
        "error",
        "-ss",
        &format!("{:.6}", seg.start),
        "-t",
        &format!("{:.6}", d + 0.5),
        "-i",
    ])
    .arg(&seg.src);

    let a_in = if let Some(ref ap) = seg.audio_src {
        cmd.args([
            "-ss",
            &format!("{:.6}", seg.start),
            "-t",
            &format!("{:.6}", d + 0.5),
            "-i",
        ])
        .arg(ap);
        "[1:a]"
    } else if seg.has_audio {
        "[0:a]"
    } else {
        cmd.args([
            "-f",
            "lavfi",
            "-t",
            &format!("{:.6}", d + 0.5),
            "-i",
            "anullsrc=r=48000:cl=stereo",
        ]);
        "[1:a]"
    };

    let frame = match fit {
        FitMode::Crop => format!("scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"),
        FitMode::Pad => {
            format!("scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black")
        }
    };
    let fps_str = format!("{}/{}", fps.num, fps.den);
    let vf = format!(
        "[0:v]{frame},setsar=1,fps={fps_str},format=yuv420p,trim=end_frame={n},setpts=PTS-STARTPTS[v]"
    );
    let fade_out_st = (d - fade).max(0.0);
    let af = format!(
        "{a_in}aformat=sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS,\
         apad,atrim=0:{d:.6},afade=t=in:d={fade:.4},afade=t=out:st={fade_out_st:.6}:d={fade:.4}[a]"
    );

    cmd.args([
        "-filter_complex",
        &format!("{vf};{af}"),
        "-map",
        "[v]",
        "-map",
        "[a]",
    ]);
    cmd.args(venc_args(enc));
    cmd.args([
        "-frames:v",
        &n.to_string(),
        "-c:a",
        "pcm_s16le",
        "-video_track_timescale",
        &(fps.num * 10).to_string(),
    ])
    .arg(dst);

    cmd
}

pub fn render_segment(
    tools: &ToolPaths,
    seg: &Segment,
    dst: &Path,
    w: i32,
    h: i32,
    fps: Rational,
    enc: VideoEncoder,
    fit: FitMode,
    cancel: &AtomicBool,
) -> Result<(), RenderError> {
    let cmd = build_segment_cmd(tools, seg, dst, w, h, fps, enc, fit);
    let r = run_cancellable(cmd, "ffmpeg", cancel)?;
    if r.status.success() {
        return Ok(());
    }
    if let Some(sw) = enc.software_fallback() {
        let cmd2 = build_segment_cmd(tools, seg, dst, w, h, fps, sw, fit);
        let r2 = run_cancellable(cmd2, "ffmpeg", cancel)?;
        if r2.status.success() {
            return Ok(());
        }
        let err = String::from_utf8_lossy(&r2.stderr);
        let tail: String = err.chars().rev().take(1500).collect::<Vec<_>>().into_iter().rev().collect();
        return Err(RenderError::Segment {
            clip: seg.src.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string(),
            start: seg.start,
            stderr: tail,
        });
    }
    let err = String::from_utf8_lossy(&r.stderr);
    let tail: String = err.chars().rev().take(1500).collect::<Vec<_>>().into_iter().rev().collect();
    Err(RenderError::Segment {
        clip: seg.src.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string(),
        start: seg.start,
        stderr: tail,
    })
}

pub fn render(
    tools: &ToolPaths,
    segments: &[Segment],
    out: &Path,
    w: i32,
    h: i32,
    fps: Rational,
    codec: CodecPreset,
    loudnorm: bool,
    fit: FitMode,
    cancel: &AtomicBool,
    on_log: &(dyn Fn(&str) + Sync),
    on_progress: &(dyn Fn(f64, &str) + Sync),
) -> Result<(PathBuf, VideoEncoder), RenderError> {
    if segments.is_empty() {
        return Err(RenderError::NoSegments);
    }
    let stem = out.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let tmp = out.parent().unwrap_or(Path::new(".")).join(format!(".{stem}_tmp"));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp)?;

    let res = (|| -> Result<(PathBuf, VideoEncoder), RenderError> {
        let enc = pick_encoder(tools, codec, cancel)?;
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let workers = if enc.is_hw() { 3 } else { (cpus / 2).max(2) };

        on_log(&format!(
            "Render {} segmen ({}, {} worker) -> {}x{} @ {:.3}fps",
            segments.len(),
            enc.label(),
            workers,
            w,
            h,
            fps.as_f64()
        ));

        let parts: Vec<PathBuf> = (0..segments.len())
            .map(|i| tmp.join(format!("seg_{i:05}.mov")))
            .collect();

        let done = AtomicUsize::new(0);
        let total = segments.len();

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;

        pool.install(|| {
            segments
                .par_iter()
                .zip(parts.par_iter())
                .try_for_each(|(seg, part)| -> Result<(), RenderError> {
                    render_segment(tools, seg, part, w, h, fps, enc, fit, cancel)?;
                    let cur = done.fetch_add(1, Ordering::SeqCst) + 1;
                    on_progress(
                        0.9 * (cur as f64 / total as f64),
                        &format!("Render segmen {cur}/{total}"),
                    );
                    if cur % 20 == 0 || cur == total {
                        on_log(&format!("  segmen {cur}/{total}"));
                    }
                    Ok(())
                })
        })?;

        on_progress(
            0.9,
            if loudnorm {
                "Gabung segmen + normalisasi audio"
            } else {
                "Gabung segmen"
            },
        );

        let lst = tmp.join("list.txt");
        let mut list_content = String::new();
        for p in &parts {
            let escaped = p.to_string_lossy().replace('\'', "'\\''");
            list_content.push_str(&format!("file '{escaped}'\n"));
        }
        fs::write(&lst, list_content)?;

        let mut cmd = Command::new(&tools.ffmpeg);
        cmd.args(["-y", "-v", "error", "-f", "concat", "-safe", "0", "-i"])
            .arg(&lst)
            .args(["-c:v", "copy"]);
        if enc.is_hevc() {
            cmd.args(["-tag:v", "hvc1"]);
        }
        cmd.args(["-c:a", "aac", "-b:a", "256k"]);
        if loudnorm {
            cmd.args(["-af", "loudnorm=I=-14:TP=-1.0:LRA=11"]);
        }
        cmd.args(["-movflags", "+faststart"]).arg(out);

        let r = run_cancellable(cmd, "ffmpeg", cancel)?;
        if !r.status.success() {
            let err = String::from_utf8_lossy(&r.stderr);
            let tail: String = err.chars().rev().take(1500).collect::<Vec<_>>().into_iter().rev().collect();
            return Err(RenderError::Concat(tail));
        }
        Ok((out.to_path_buf(), enc))
    })();

    let _ = fs::remove_dir_all(&tmp);
    res
}
