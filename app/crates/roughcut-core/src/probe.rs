//! Media probing (`ffprobe`) and input collection / ordering.

use crate::ffmpeg::{run_cancellable, ToolError, ToolPaths};
use crate::rational::{snap_fps, Rational};
use chrono::DateTime;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::time::UNIX_EPOCH;
use thiserror::Error;

pub const VIDEO_EXTS: &[&str] = &[
    "mp4", "mov", "m4v", "mkv", "mts", "m2ts", "avi", "webm", "3gp",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SortOrder {
    Time,
    Name,
    None,
}

impl Default for SortOrder {
    fn default() -> Self {
        Self::Time
    }
}

#[derive(Debug, Error)]
pub enum ProbeError {
    #[error("Input tidak ditemukan: {0}")]
    NotFound(String),
    #[error("ffprobe gagal pada {path}: {msg}")]
    Ffprobe { path: String, msg: String },
    #[error(transparent)]
    Tool(#[from] ToolError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Clip {
    pub path: PathBuf,
    pub file_size: u64,
    pub duration: f64,
    pub has_video: bool,
    pub has_audio: bool,
    pub width: i32,
    pub height: i32,
    pub fps: Rational,
    pub timecode_start: f64,
    pub creation_time: Option<String>,
    pub audio_channels: i32,
    pub codec_name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeOut {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
    tags: Option<serde_json::Map<String, serde_json::Value>>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    codec_name: Option<String>,
    width: Option<i32>,
    height: Option<i32>,
    channels: Option<i32>,
    duration: Option<String>,
    nb_frames: Option<String>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
    disposition: Option<FfprobeDisposition>,
    tags: Option<serde_json::Map<String, serde_json::Value>>,
    side_data_list: Option<Vec<serde_json::Map<String, serde_json::Value>>>,
}

#[derive(Debug, Deserialize)]
struct FfprobeDisposition {
    attached_pic: Option<i32>,
}

fn tag_str(tags: Option<&serde_json::Map<String, serde_json::Value>>, key: &str) -> Option<String> {
    let map = tags?;
    if let Some(v) = map.get(key).and_then(|v| v.as_str()) {
        return Some(v.to_string());
    }
    // Case-insensitive fallback (e.g. "Timecode" vs "timecode")
    for (k, v) in map {
        if k.eq_ignore_ascii_case(key) {
            if let Some(s) = v.as_str() {
                return Some(s.to_string());
            }
        }
    }
    None
}

fn parse_rotation(s: &FfprobeStream) -> i32 {
    if let Some(rot) = tag_str(s.tags.as_ref(), "rotate") {
        if let Ok(v) = rot.trim().parse::<f64>() {
            return v as i32;
        }
    }
    if let Some(ref sd_list) = s.side_data_list {
        for sd in sd_list {
            if let Some(v) = sd.get("rotation") {
                if let Some(num) = v.as_f64() {
                    return num as i32;
                }
                if let Some(st) = v.as_str() {
                    if let Ok(num) = st.trim().parse::<f64>() {
                        return num as i32;
                    }
                }
            }
        }
    }
    0
}

fn tc_to_seconds(tc: &str, fps: Rational) -> f64 {
    let cleaned = tc.trim().replace(';', ":");
    let parts: Vec<&str> = cleaned.split(':').collect();
    if parts.len() != 4 {
        return 0.0;
    }
    let Ok(h) = parts[0].parse::<i64>() else { return 0.0 };
    let Ok(m) = parts[1].parse::<i64>() else { return 0.0 };
    let Ok(s) = parts[2].parse::<i64>() else { return 0.0 };
    let Ok(fr) = parts[3].parse::<i64>() else { return 0.0 };
    let nominal = fps.as_f64().round() as i64;
    let frames = ((h * 60 + m) * 60 + s) * nominal + fr;
    frames as f64 / fps.as_f64()
}

pub fn creation_ts(ct: Option<&str>) -> Option<f64> {
    let s = ct?.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Some(dt.timestamp() as f64 + dt.timestamp_subsec_nanos() as f64 * 1e-9);
    }
    // Also handle "YYYY-MM-DD HH:MM:SS" or "+0000" variants
    if let Ok(dt) = DateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S%.f%z") {
        return Some(dt.timestamp() as f64);
    }
    if let Ok(dt) = DateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S%z") {
        return Some(dt.timestamp() as f64);
    }
    if let Ok(ndt) = chrono::NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S") {
        return Some(ndt.and_utc().timestamp() as f64);
    }
    None
}

pub fn probe(tools: &ToolPaths, path: &Path, cancel: &AtomicBool) -> Result<Clip, ProbeError> {
    let abs = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let file_size = fs::metadata(&abs).map(|m| m.len()).unwrap_or(0);

    let mut cmd = Command::new(&tools.ffprobe);
    cmd.args([
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
    ])
    .arg(&abs);

    let out = run_cancellable(cmd, "ffprobe", cancel)?;
    if !out.status.success() {
        return Err(ProbeError::Ffprobe {
            path: abs.display().to_string(),
            msg: String::from_utf8_lossy(&out.stderr).to_string(),
        });
    }

    let parsed: FfprobeOut = serde_json::from_slice(&out.stdout).map_err(|e| ProbeError::Ffprobe {
        path: abs.display().to_string(),
        msg: format!("JSON invalid: {e}"),
    })?;

    let v = parsed.streams.iter().find(|s| {
        s.codec_type.as_deref() == Some("video")
            && s.disposition.as_ref().and_then(|d| d.attached_pic).unwrap_or(0) == 0
    });
    let a = parsed
        .streams
        .iter()
        .find(|s| s.codec_type.as_deref() == Some("audio"));

    let dur = parsed
        .format
        .as_ref()
        .and_then(|f| f.duration.as_deref())
        .or_else(|| v.and_then(|s| s.duration.as_deref()))
        .or_else(|| a.and_then(|s| s.duration.as_deref()))
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);

    let creation_time = parsed
        .format
        .as_ref()
        .and_then(|f| tag_str(f.tags.as_ref(), "creation_time"));

    let mut clip = Clip {
        path: abs,
        file_size,
        duration: dur,
        has_video: v.is_some(),
        has_audio: a.is_some(),
        width: 1920,
        height: 1080,
        fps: Rational::from_int(30),
        timecode_start: 0.0,
        creation_time,
        audio_channels: a.and_then(|s| s.channels).unwrap_or(2),
        codec_name: v.and_then(|s| s.codec_name.clone()),
    };

    if let Some(vs) = v {
        let mut w = vs.width.unwrap_or(1920);
        let mut h = vs.height.unwrap_or(1080);
        if parse_rotation(vs).abs() % 180 == 90 {
            std::mem::swap(&mut w, &mut h);
        }
        clip.width = w;
        clip.height = h;
        let raw_fps = vs
            .avg_frame_rate
            .as_deref()
            .and_then(Rational::from_str_ratio)
            .or_else(|| vs.r_frame_rate.as_deref().and_then(Rational::from_str_ratio));
        clip.fps = snap_fps(raw_fps);

        let stream_dur = vs
            .duration
            .as_deref()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|&d| d.is_finite() && d > 0.0)
            .or_else(|| {
                vs.nb_frames
                    .as_deref()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .filter(|&n| n > 0)
                    .map(|n| n as f64 / clip.fps.as_f64())
            });
        if let Some(vd) = stream_dur {
            clip.duration = vd;
        }

        let tc = tag_str(vs.tags.as_ref(), "timecode")
            .or_else(|| {
                parsed
                    .format
                    .as_ref()
                    .and_then(|f| tag_str(f.tags.as_ref(), "timecode"))
            })
            .or_else(|| {
                parsed
                    .streams
                    .iter()
                    .find_map(|s| tag_str(s.tags.as_ref(), "timecode"))
            });
        if let Some(tc_str) = tc {
            clip.timecode_start = tc_to_seconds(&tc_str, clip.fps);
        }
    }

    Ok(clip)
}

fn is_video_file(p: &Path) -> bool {
    let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if name.starts_with('.') || name.ends_with("_roughcut.mp4") {
        return false;
    }
    let Some(ext) = p.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    VIDEO_EXTS.contains(&lower.as_str())
}

pub fn collect_inputs(inputs: &[PathBuf]) -> Result<Vec<PathBuf>, ProbeError> {
    let mut files = Vec::new();
    for p in inputs {
        if p.is_dir() {
            let mut dir_files = Vec::new();
            for entry in fs::read_dir(p)? {
                let entry = entry?;
                let path = entry.path();
                if path.is_file() && is_video_file(&path) {
                    dir_files.push(path);
                }
            }
            files.extend(dir_files);
        } else if p.is_file() {
            files.push(p.clone());
        } else {
            return Err(ProbeError::NotFound(p.display().to_string()));
        }
    }
    let mut seen = HashSet::new();
    let mut uniq = Vec::new();
    for f in files {
        let r = fs::canonicalize(&f).unwrap_or(f);
        if seen.insert(r.clone()) {
            uniq.push(r);
        }
    }
    Ok(uniq)
}

pub fn sort_clips(clips: &mut [Clip], sort: SortOrder) {
    match sort {
        SortOrder::None => {}
        SortOrder::Name => {
            clips.sort_by(|a, b| {
                let na = a
                    .path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_lowercase();
                let nb = b
                    .path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_lowercase();
                na.cmp(&nb)
            });
        }
        SortOrder::Time => {
            clips.sort_by(|a, b| {
                let ta = clip_sort_ts(a);
                let tb = clip_sort_ts(b);
                ta.total_cmp(&tb).then_with(|| {
                    let na = a
                        .path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("")
                        .to_lowercase();
                    let nb = b
                        .path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("")
                        .to_lowercase();
                    na.cmp(&nb)
                })
            });
        }
    }
}

fn clip_sort_ts(c: &Clip) -> f64 {
    if let Some(ts) = creation_ts(c.creation_time.as_deref()) {
        return ts;
    }
    fs::metadata(&c.path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}
