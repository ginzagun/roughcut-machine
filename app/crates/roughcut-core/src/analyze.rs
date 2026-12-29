//! Audio silence, black frame, blur, shake, and unpurpose-shot analysis (pure Rust + ffmpeg).

use crate::ffmpeg::{run_cancellable, ToolError, ToolPaths};
use crate::intervals::{bad_runs, merge, prune_orphans, subtract, Interval};
use crate::probe::{Clip, SortOrder};
use crate::speech::{speech_keep, Word, WordStatus};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::Command;
use std::sync::{atomic::AtomicBool, OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TranscribeEngine {
    Silence,
    Stockshot,
    Gemini,
}

impl Default for TranscribeEngine {
    fn default() -> Self {
        Self::Silence
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CodecPreset {
    Hevc,
    H264,
}

impl Default for CodecPreset {
    fn default() -> Self {
        Self::Hevc
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OrientationPreset {
    Source,
    Horizontal,
    Vertical,
    Square,
}

impl Default for OrientationPreset {
    fn default() -> Self {
        Self::Source
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ResolutionPreset {
    Source,
    #[serde(rename = "4k")]
    P2160,
    #[serde(rename = "1080p")]
    P1080,
    #[serde(rename = "720p")]
    P720,
}

impl Default for ResolutionPreset {
    fn default() -> Self {
        Self::Source
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FitMode {
    Pad,
    Crop,
}

impl Default for FitMode {
    fn default() -> Self {
        Self::Pad
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub engine: TranscribeEngine,
    pub lang: String,
    #[serde(skip_serializing)]
    pub gemini_api_key: Option<String>,
    pub diarize: bool,
    pub sentence_aware: bool,
    pub sentence_pause: f64,
    pub phrase_pause: f64,
    pub remove_fillers: bool,
    pub remove_retakes: bool,
    pub remove_stutter: bool,
    pub retake_lookahead: usize,
    pub retake_window: f64,
    pub retake_threshold: f64,
    pub denoise: bool,
    pub dedup: bool,
    pub dedup_visual: bool,
    pub max_pause: f64,
    pub pad_before: f64,
    pub pad_after: f64,
    pub silence_db: f64,
    pub min_segment: f64,
    pub min_clip: f64,
    pub broll_trim: f64,
    pub broll_orphan: f64,
    pub broll_tail_orphan: f64,
    pub remove_black: bool,
    pub remove_blur: bool,
    pub remove_shaky: bool,
    pub remove_unpurpose: bool,
    pub shake_jitter: f64,
    pub shake_motion: f64,
    pub shake_min_len: f64,
    pub settle_jitter: f64,
    pub settle_motion: f64,
    pub codec: CodecPreset,
    pub orientation: OrientationPreset,
    pub resolution: ResolutionPreset,
    pub fit: FitMode,
    pub loudnorm: bool,
    pub render_video: bool,
    pub write_fcpxml: bool,
    pub write_srt: bool,
    pub write_shotlist: bool,
    pub sort: SortOrder,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            engine: TranscribeEngine::Silence,
            lang: "id".to_string(),
            gemini_api_key: None,
            diarize: true,
            sentence_aware: false,
            sentence_pause: 0.60,
            phrase_pause: 1.20,
            remove_fillers: true,
            remove_retakes: true,
            remove_stutter: false,
            retake_lookahead: 4,
            retake_window: 45.0,
            retake_threshold: 0.75,
            denoise: false,
            dedup: true,
            dedup_visual: true,
            max_pause: 0.60,
            pad_before: 0.12,
            pad_after: 0.22,
            silence_db: -35.0,
            min_segment: 0.35,
            min_clip: 0.80,
            broll_trim: 0.30,
            broll_orphan: 2.5,
            broll_tail_orphan: 5.0,
            remove_black: true,
            remove_blur: true,
            remove_shaky: true,
            remove_unpurpose: true,
            shake_jitter: 2.0,
            shake_motion: 5.0,
            shake_min_len: 3.0,
            settle_jitter: 1.5,
            settle_motion: 2.5,
            codec: CodecPreset::Hevc,
            orientation: OrientationPreset::Source,
            resolution: ResolutionPreset::Source,
            fit: FitMode::Pad,
            loudnorm: false,
            render_video: true,
            write_fcpxml: false,
            write_srt: true,
            write_shotlist: true,
            sort: SortOrder::Time,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WindowStat {
    pub t0: f64,
    pub t1: f64,
    pub motion: f64,
    pub brightness: f64,
    pub sharpness: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VisualStats {
    pub avg_sharpness: f64,
    pub avg_brightness: f64,
    pub avg_motion: f64,
    pub motion_level: String,
    pub windows: Vec<WindowStat>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VisualIssues {
    pub blurs: Vec<Interval>,
    pub shakes: Vec<Interval>,
    pub overexposed: Vec<Interval>,
    pub dark: Vec<Interval>,
    pub finger_covered: Vec<Interval>,
    pub flat_empty: Vec<Interval>,
    pub stats: VisualStats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ClipKind {
    Speech,
    Broll,
    Dropped,
}

#[derive(Debug, Clone)]
pub struct ClipAnalysis {
    pub clip: Clip,
    pub kind: ClipKind,
    pub words: Vec<Word>,
    pub keep: Vec<Interval>,
    pub silences: Vec<Interval>,
    pub blacks: Vec<Interval>,
    pub visual: VisualIssues,
    pub note: String,
}

impl ClipAnalysis {
    pub fn new(clip: Clip) -> Self {
        Self {
            clip,
            kind: ClipKind::Speech,
            words: Vec::new(),
            keep: Vec::new(),
            silences: Vec::new(),
            blacks: Vec::new(),
            visual: VisualIssues::default(),
            note: String::new(),
        }
    }
}

fn silence_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"silence_(start|end):\s*(-?[\d.]+)").unwrap())
}

fn black_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"black_start:([\d.]+)\s+black_end:([\d.]+)").unwrap())
}

/// Single ffmpeg decode pass: silencedetect (on denoised audio if given) + blackdetect.
pub fn detect_silence_black(
    tools: &ToolPaths,
    clip: &Clip,
    s: &Settings,
    audio_src: Option<&Path>,
    cancel: &AtomicBool,
) -> Result<(Vec<Interval>, Vec<Interval>), ToolError> {
    let mut cmd = Command::new(&tools.ffmpeg);
    cmd.args(["-hide_banner", "-nostats", "-i"]).arg(&clip.path);
    if let Some(ap) = audio_src {
        cmd.arg("-i").arg(ap);
    }

    if clip.has_audio && s.engine != TranscribeEngine::Stockshot {
        if audio_src.is_some() {
            cmd.args(["-map", "1:a"]);
        }
        cmd.args(["-af", &format!("silencedetect=noise={}dB:d=0.25", s.silence_db)]);
    } else {
        cmd.arg("-an");
    }

    if clip.has_video && s.remove_black {
        if audio_src.is_some() {
            cmd.args(["-map", "0:v"]);
        }
        cmd.args(["-vf", "blackdetect=d=0.4:pix_th=0.10"]);
    } else {
        cmd.arg("-vn");
    }

    cmd.args(["-f", "null", "-"]);
    let out = run_cancellable(cmd, "ffmpeg", cancel)?;
    let err = String::from_utf8_lossy(&out.stderr);

    let mut silences = Vec::new();
    let mut cur_start: Option<f64> = None;
    for cap in silence_re().captures_iter(&err) {
        let t = cap[2].parse::<f64>().unwrap_or(0.0).max(0.0);
        if &cap[1] == "start" {
            cur_start = Some(t);
        } else if let Some(st) = cur_start.take() {
            if t > st {
                silences.push((st, t));
            }
        }
    }
    if let Some(st) = cur_start {
        if clip.duration > st {
            silences.push((st, clip.duration));
        }
    }
    if !clip.has_audio {
        silences = vec![(0.0, clip.duration)];
    }

    let mut blacks = Vec::new();
    for cap in black_re().captures_iter(&err) {
        let a = cap[1].parse::<f64>().unwrap_or(0.0);
        let b = cap[2].parse::<f64>().unwrap_or(0.0);
        if b > a {
            blacks.push((a, b));
        }
    }

    Ok((silences, blacks))
}

#[derive(Debug, Clone)]
struct FrameMetrics {
    t: f64,
    mean_y: f64,
    std_y: f64,
    pct_blown: f64,
    mean_r: f64,
    mean_g: f64,
    mean_b: f64,
    sharpness: f64,
    edge_ratio: f64,
    dx_pct: f64, // % of width per 0.1s
    dy_pct: f64, // % of height per 0.1s
}

fn scaled_dims(w: i32, h: i32, max_side: i32) -> (usize, usize) {
    let w = w.max(2);
    let h = h.max(2);
    if w >= h {
        let sw = max_side - (max_side % 2);
        let sh = (((sw as f64 * h as f64 / w as f64).round() as i32) / 2 * 2).max(2);
        (sw as usize, sh as usize)
    } else {
        let sh = max_side - (max_side % 2);
        let sw = (((sh as f64 * w as f64 / h as f64).round() as i32) / 2 * 2).max(2);
        (sw as usize, sh as usize)
    }
}

/// Estimate global camera translation (dx, dy in pixels) between `prev` and `curr` luma frames
/// using a 4x3 grid of textured blocks and coarse-to-fine SAD search.
fn estimate_motion_px(prev: &[f32], curr: &[f32], w: usize, h: usize) -> (f64, f64) {
    let margin = 12usize;
    if w <= margin * 2 + 16 || h <= margin * 2 + 12 {
        return (0.0, 0.0);
    }
    let cols = 4usize;
    let rows = 3usize;
    let inner_w = w - 2 * margin;
    let inner_h = h - 2 * margin;
    let bw = inner_w / cols;
    let bh = inner_h / rows;
    if bw < 6 || bh < 6 {
        return (0.0, 0.0);
    }

    let mut dxs = Vec::with_capacity(cols * rows);
    let mut dys = Vec::with_capacity(cols * rows);
    let r = margin as isize;

    for gy in 0..rows {
        for gx in 0..cols {
            let x0 = margin + gx * bw;
            let y0 = margin + gy * bh;

            // Check block texture (average adjacent pixel diff) to ignore flat sky/wall blocks.
            let mut tex_sum = 0.0f32;
            let mut tex_n = 0usize;
            for y in y0..(y0 + bh) {
                let row_off = y * w;
                for x in x0..(x0 + bw - 1) {
                    tex_sum += (prev[row_off + x + 1] - prev[row_off + x]).abs();
                    tex_n += 1;
                }
            }
            if tex_n == 0 || (tex_sum / tex_n as f32) < 3.0 {
                continue;
            }

            let sad = |dx: isize, dy: isize| -> f32 {
                let mut total = 0.0f32;
                for y in (y0..(y0 + bh)).step_by(2) {
                    let py = y * w;
                    let cy = ((y as isize + dy) as usize) * w;
                    for x in (x0..(x0 + bw)).step_by(2) {
                        let cx = (x as isize + dx) as usize;
                        total += (prev[py + x] - curr[cy + cx]).abs();
                    }
                }
                total
            };

            // Coarse search step 2
            let mut best_dx = 0isize;
            let mut best_dy = 0isize;
            let mut best_sad = sad(0, 0);
            for dy in (-r..=r).step_by(2) {
                for dx in (-r..=r).step_by(2) {
                    let s = sad(dx, dy);
                    if s < best_sad {
                        best_sad = s;
                        best_dx = dx;
                        best_dy = dy;
                    }
                }
            }
            // Refine ±1 around coarse optimum
            let c_dx = best_dx;
            let c_dy = best_dy;
            for dy in (c_dy - 1).max(-r)..=(c_dy + 1).min(r) {
                for dx in (c_dx - 1).max(-r)..=(c_dx + 1).min(r) {
                    let s = sad(dx, dy);
                    if s < best_sad {
                        best_sad = s;
                        best_dx = dx;
                        best_dy = dy;
                    }
                }
            }

            dxs.push(best_dx as f64);
            dys.push(best_dy as f64);
        }
    }

    if dxs.len() < 3 {
        return (0.0, 0.0);
    }
    dxs.sort_by(|a, b| a.total_cmp(b));
    dys.sort_by(|a, b| a.total_cmp(b));
    let mid = dxs.len() / 2;
    (dxs[mid], dys[mid])
}

/// Detect a sudden change at the tail of `delta`, shorter than the sustained shake detector.
/// Compare luma changes against the previous second. For motion starting
/// earlier, require a sustained burst that stays active until the end.
/// A steady pan or one isolated flash should not qualify.
fn tail_swing_onset(delta: &[f64], fps: f64) -> Option<usize> {
    let span = fps.round() as usize;
    if delta.len() < 2 * span || span < 2 {
        return None;
    }
    let split = delta.len() - span;
    let first = split.saturating_sub(span).max(span);
    for start in first..delta.len() - 1 {
        let anchor = start.min(split);
        let mut prior = delta[anchor - span..anchor].to_vec();
        prior.sort_by(f64::total_cmp);
        let baseline = prior[span / 2];
        let tail = &delta[start..];
        if start < split {
            let strong = tail.iter().take(5).any(|&d| d >= 30.0);
            let sustained = tail[..3].iter().all(|&d| d >= (1.8 * baseline).max(17.0));
            if !strong || !sustained || tail.iter().any(|&d| d < 12.0) {
                continue;
            }
        } else {
            let threshold = (2.1 * baseline).max(17.0);
            if tail[0].min(tail[1]) < threshold || tail[0].max(tail[1]) < 24.0 {
                continue;
            }
        }
        // delta[i] spans samples i and i+1. Back up before the acceleration.
        let mut onset = start;
        while onset > first && delta[onset - 1] > (baseline * 1.4).max(9.0) {
            onset -= 1;
        }
        return Some(onset);
    }
    None
}

fn stop_swing(delta: &[f64], fps: f64, duration: f64) -> Option<Interval> {
    tail_swing_onset(delta, fps).map(|onset| (((onset as f64 - 0.5) / fps).max(0.0), duration))
}

fn start_swing(delta: &[f64], fps: f64, duration: f64) -> Option<Interval> {
    let rev: Vec<f64> = delta.iter().rev().copied().collect();
    tail_swing_onset(&rev, fps)
        .map(|onset| (0.0, (((delta.len() - onset) as f64 + 0.5) / fps).min(duration)))
}

/// Decode low-res RGB24 frames via ffmpeg (6 fps, longest side 160 px) and compute all visual checks
/// in one pure-Rust pass.
pub fn detect_visual_issues(
    tools: &ToolPaths,
    clip: &Clip,
    s: &Settings,
    cancel: &AtomicBool,
) -> Result<VisualIssues, ToolError> {
    if !clip.has_video || clip.duration < 2.0 {
        return Ok(VisualIssues::default());
    }
    if !(s.remove_blur || s.remove_shaky || s.remove_unpurpose) {
        return Ok(VisualIssues::default());
    }

    let fps = 6.0f64;
    let (w, h) = scaled_dims(clip.width, clip.height, 160);
    let mut cmd = Command::new(&tools.ffmpeg);
    cmd.args(["-v", "error", "-i"])
        .arg(&clip.path)
        .args([
            "-an",
            "-sn",
            "-vf",
            &format!("fps=6,scale={w}:{h},format=rgb24"),
            "-f",
            "rawvideo",
            "-",
        ]);
    let out = run_cancellable(cmd, "ffmpeg", cancel)?;
    if !out.status.success() {
        return Ok(VisualIssues::default());
    }

    let frame_bytes = w * h * 3;
    let n_frames = out.stdout.len() / frame_bytes;
    if n_frames < (fps * 2.0) as usize {
        return Ok(VisualIssues::default());
    }

    let mut rows = Vec::with_capacity(n_frames);
    let mut delta = Vec::new();
    let mut prev_y: Option<Vec<f32>> = None;
    let mut y_buf = vec![0.0f32; w * h];
    let n_pix = (w * h) as f64;
    let motion_scale = fps / 10.0; // convert per-(1/6s) step -> per-0.1s

    for idx in 0..n_frames {
        let rgb = &out.stdout[idx * frame_bytes..(idx + 1) * frame_bytes];
        let mut sum_y = 0.0f64;
        let mut sum_y2 = 0.0f64;
        let mut sum_r = 0.0f64;
        let mut sum_g = 0.0f64;
        let mut sum_b = 0.0f64;
        let mut blown = 0usize;

        for p in 0..(w * h) {
            let r = rgb[p * 3] as f64;
            let g = rgb[p * 3 + 1] as f64;
            let b = rgb[p * 3 + 2] as f64;
            let y = 0.299 * r + 0.587 * g + 0.114 * b;
            y_buf[p] = y as f32;
            sum_y += y;
            sum_y2 += y * y;
            sum_r += r;
            sum_g += g;
            sum_b += b;
            if y >= 245.0 {
                blown += 1;
            }
        }

        let mean_y = sum_y / n_pix;
        let var_y = (sum_y2 / n_pix - mean_y * mean_y).max(0.0);
        let std_y = var_y.sqrt();

        // 4-neighbor Laplacian variance + gradient edge density on interior pixels
        let mut lap_sum = 0.0f64;
        let mut lap_sum2 = 0.0f64;
        let mut edges = 0usize;
        let interior = ((w - 2) * (h - 2)).max(1) as f64;

        for y in 1..(h - 1) {
            let row = y * w;
            for x in 1..(w - 1) {
                let p = row + x;
                let c = y_buf[p] as f64;
                let l = y_buf[p - 1] as f64;
                let r = y_buf[p + 1] as f64;
                let u = y_buf[p - w] as f64;
                let d = y_buf[p + w] as f64;
                let lap = l + r + u + d - 4.0 * c;
                lap_sum += lap;
                lap_sum2 += lap * lap;
                let gx = (r - l).abs();
                let gy = (d - u).abs();
                if gx + gy >= 28.0 {
                    edges += 1;
                }
            }
        }
        let lap_mean = lap_sum / interior;
        let sharpness = (lap_sum2 / interior - lap_mean * lap_mean).max(0.0);
        let edge_ratio = edges as f64 / interior;

        let (dx_pct, dy_pct) = if s.remove_shaky {
            if let Some(ref py) = prev_y {
                let diff = py.iter().zip(&y_buf).map(|(a, b)| (a - b).abs() as f64).sum::<f64>();
                delta.push(diff / n_pix);
                let (dx, dy) = estimate_motion_px(py, &y_buf, w, h);
                (
                    (dx / w as f64) * 100.0 * motion_scale,
                    (dy / h as f64) * 100.0 * motion_scale,
                )
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        };

        rows.push(FrameMetrics {
            t: idx as f64 / fps,
            mean_y,
            std_y,
            pct_blown: blown as f64 / n_pix,
            mean_r: sum_r / n_pix,
            mean_g: sum_g / n_pix,
            mean_b: sum_b / n_pix,
            sharpness,
            edge_ratio,
            dx_pct,
            dy_pct,
        });

        prev_y = Some(y_buf.clone());
    }

    // Median sharpness over non-dark frames (mean_y > 20)
    let mut sharp_vals: Vec<f64> = rows
        .iter()
        .filter(|r| r.mean_y > 20.0)
        .map(|r| r.sharpness)
        .collect();
    sharp_vals.sort_by(|a, b| a.total_cmp(b));
    let med_sharp = if sharp_vals.is_empty() {
        0.0
    } else {
        sharp_vals[sharp_vals.len() / 2]
    };

    // Evaluate 1.0s windows stepped every 0.5s
    let mut times = Vec::new();
    let mut shaky_flags = Vec::new();
    let mut unsettled = Vec::new();
    let mut blur_flags = Vec::new();
    let mut overexp_flags = Vec::new();
    let mut dark_flags = Vec::new();
    let mut finger_flags = Vec::new();
    let mut flat_flags = Vec::new();
    let mut win_stats = Vec::new();

    let mut w0 = 0.0f64;
    while w0 < clip.duration - 0.25 {
        let win: Vec<&FrameMetrics> = rows
            .iter()
            .filter(|r| r.t >= w0 && r.t < w0 + 1.0)
            .collect();
        if win.len() >= 2 {
            let n = win.len() as f64;
            let mean_dx = win.iter().map(|r| r.dx_pct).sum::<f64>() / n;
            let mean_dy = win.iter().map(|r| r.dy_pct).sum::<f64>() / n;
            let motion = win.iter().map(|r| r.dx_pct.hypot(r.dy_pct)).sum::<f64>() / n;
            let jitter = win
                .iter()
                .map(|r| (r.dx_pct - mean_dx).hypot(r.dy_pct - mean_dy))
                .sum::<f64>()
                / n;

            let win_y = win.iter().map(|r| r.mean_y).sum::<f64>() / n;
            let win_std = win.iter().map(|r| r.std_y).sum::<f64>() / n;
            let win_blown = win.iter().map(|r| r.pct_blown).sum::<f64>() / n;
            let win_r = win.iter().map(|r| r.mean_r).sum::<f64>() / n;
            let win_g = win.iter().map(|r| r.mean_g).sum::<f64>() / n;
            let win_b = win.iter().map(|r| r.mean_b).sum::<f64>() / n;
            let win_edge = win.iter().map(|r| r.edge_ratio).sum::<f64>() / n;

            let non_dark_sharp: Vec<f64> = win
                .iter()
                .filter(|r| r.mean_y > 20.0)
                .map(|r| r.sharpness)
                .collect();
            let win_sharp = if non_dark_sharp.is_empty() {
                None
            } else {
                Some(non_dark_sharp.iter().sum::<f64>() / non_dark_sharp.len() as f64)
            };

            times.push(w0);
            shaky_flags.push(jitter >= s.shake_jitter && motion >= s.shake_motion);
            unsettled.push(jitter >= s.settle_jitter || motion >= s.settle_motion);

            let is_blur = if let Some(ws) = win_sharp {
                (med_sharp > 0.0 && ws < 0.30 * med_sharp && ws < 80.0)
                    || (ws < 12.0 && win_std >= 10.0)
            } else {
                false
            };
            blur_flags.push(is_blur);

            let is_over = win_y > 238.0 && win_blown > 0.70;
            let is_dark = win_y < 14.0 && win_std < 12.0;
            let is_finger = win_edge < 0.015
                && win_r > 1.25 * win_g
                && win_r > 1.35 * win_b
                && win_y < 180.0;
            let is_flat = win_edge < 0.012
                && win_std < 14.0
                && win_sharp.map(|ws| ws < 18.0).unwrap_or(false)
                && !is_over
                && !is_dark
                && !is_finger;

            overexp_flags.push(is_over);
            dark_flags.push(is_dark);
            finger_flags.push(is_finger);
            flat_flags.push(is_flat);
            win_stats.push(WindowStat {
                t0: (w0 * 100.0).round() / 100.0,
                t1: ((w0 + 1.0).min(clip.duration) * 100.0).round() / 100.0,
                motion: (motion * 100.0).round() / 100.0,
                brightness: (win_y * 10.0).round() / 10.0,
                sharpness: (win_sharp.unwrap_or(0.0) * 10.0).round() / 10.0,
            });
        }
        w0 += 0.5;
    }

    let avg_motion = if win_stats.is_empty() {
        0.0
    } else {
        win_stats.iter().map(|w| w.motion).sum::<f64>() / win_stats.len() as f64
    };
    let avg_sharpness = if sharp_vals.is_empty() {
        0.0
    } else {
        sharp_vals.iter().sum::<f64>() / sharp_vals.len() as f64
    };
    let avg_brightness = if rows.is_empty() {
        0.0
    } else {
        rows.iter().map(|r| r.mean_y).sum::<f64>() / rows.len() as f64
    };
    let motion_level = if avg_motion < 0.6 {
        "static"
    } else if avg_motion < 2.5 {
        "smooth"
    } else {
        "dynamic"
    }
    .to_string();

    Ok(VisualIssues {
        blurs: if s.remove_blur {
            bad_runs(&times, &blur_flags, 1.0, clip.duration, 1.2, 0.5, None)
        } else {
            Vec::new()
        },
        shakes: if s.remove_shaky {
            let mut cuts = bad_runs(
                &times,
                &shaky_flags,
                1.0,
                clip.duration,
                s.shake_min_len,
                1.0,
                Some(&unsettled),
            );
            if let Some(head) = start_swing(&delta, fps, clip.duration) {
                cuts.push(head);
            }
            if let Some(tail) = stop_swing(&delta, fps, clip.duration) {
                cuts.push(tail);
            }
            merge(&cuts, 0.0)
        } else {
            Vec::new()
        },
        overexposed: if s.remove_unpurpose {
            bad_runs(&times, &overexp_flags, 1.0, clip.duration, 1.0, 0.5, None)
        } else {
            Vec::new()
        },
        dark: if s.remove_unpurpose {
            bad_runs(&times, &dark_flags, 1.0, clip.duration, 1.0, 0.5, None)
        } else {
            Vec::new()
        },
        finger_covered: if s.remove_unpurpose {
            bad_runs(&times, &finger_flags, 1.0, clip.duration, 1.5, 0.5, None)
        } else {
            Vec::new()
        },
        flat_empty: if s.remove_unpurpose {
            bad_runs(&times, &flat_flags, 1.0, clip.duration, 2.5, 0.5, None)
        } else {
            Vec::new()
        },
        stats: VisualStats {
            avg_sharpness: (avg_sharpness * 10.0).round() / 10.0,
            avg_brightness: (avg_brightness * 10.0).round() / 10.0,
            avg_motion: (avg_motion * 100.0).round() / 100.0,
            motion_level,
            windows: win_stats,
        },
    })
}

pub fn speech_regions(an: &ClipAnalysis, s: &Settings) -> Vec<Interval> {
    if !an.clip.has_audio {
        return Vec::new();
    }
    let long_silences: Vec<Interval> = an
        .silences
        .iter()
        .copied()
        .filter(|&(a, b)| b - a >= s.max_pause)
        .collect();
    let regions: Vec<Interval> = subtract(&[(0.0, an.clip.duration)], &long_silences)
        .into_iter()
        .filter(|&(a, b)| b - a >= 0.15)
        .collect();

    // Continuous ambience over >95% of clip as a single block = b-roll, not speech
    let total_sound: f64 = regions.iter().map(|&(a, b)| b - a).sum();
    if regions.is_empty() || (regions.len() == 1 && total_sound > 0.95 * an.clip.duration) {
        return Vec::new();
    }
    regions
}

pub fn classify_and_finalize(an: &mut ClipAnalysis, s: &Settings) {
    let dur = an.clip.duration;
    if dur < s.min_clip || !an.clip.has_video {
        an.kind = ClipKind::Dropped;
        an.note = if an.clip.has_video {
            "klip terlalu pendek (< 0,8 dtk)".to_string()
        } else {
            "tidak ada video".to_string()
        };
        return;
    }

    if s.engine == TranscribeEngine::Stockshot {
        // One continuous shot. A room sound must never introduce a jump cut.
        let mut bad = Vec::new();
        if s.remove_black {
            bad.extend_from_slice(&an.blacks);
        }
        if s.remove_blur {
            bad.extend_from_slice(&an.visual.blurs);
        }
        if s.remove_shaky {
            bad.extend_from_slice(&an.visual.shakes);
        }
        if s.remove_unpurpose {
            bad.extend_from_slice(&an.visual.overexposed);
            bad.extend_from_slice(&an.visual.dark);
            bad.extend_from_slice(&an.visual.finger_covered);
            bad.extend_from_slice(&an.visual.flat_empty);
        }
        let minimum = s.broll_orphan.max(s.min_segment);
        let base = if dur > 2.0 * s.broll_trim {
            vec![(s.broll_trim, dur - s.broll_trim)]
        } else {
            vec![(0.0, dur)]
        };
        let clean = subtract(&base, &merge(&bad, 0.0));
        an.keep = clean.into_iter()
            .filter(|&(a, b)| b - a >= minimum)
            .max_by(|(a, b), (x, y)| (b - a).total_cmp(&(y - x)))
            .into_iter().collect();
        an.kind = if an.keep.is_empty() {
            an.note = format!("Tidak ada stokshot utuh minimal {minimum:.2} dtk");
            ClipKind::Dropped
        } else {
            ClipKind::Broll
        };
        return;
    }

    let has_asr_words = an.words.iter().any(|w| w.status == WordStatus::Keep);
    let is_speech = if has_asr_words {
        true
    } else if s.engine == TranscribeEngine::Silence {
        !speech_regions(an, s).is_empty()
    } else {
        false
    };

    let mut keep = if is_speech {
        an.kind = ClipKind::Speech;
        let mut k = if has_asr_words {
            speech_keep(&an.words, dur, s)
        } else {
            let regions = speech_regions(an, s);
            let padded: Vec<Interval> = regions
                .into_iter()
                .map(|(a, b)| ((a - s.pad_before).max(0.0), (b + s.pad_after).min(dur)))
                .collect();
            merge(&padded, 0.0)
        };
        // For speech clips, cut severe visual junk (overexposed, dark, finger, sustained blur)
        let mut severe = Vec::new();
        if s.remove_unpurpose {
            severe.extend_from_slice(&an.visual.overexposed);
            severe.extend_from_slice(&an.visual.dark);
            severe.extend_from_slice(&an.visual.finger_covered);
        }
        if s.remove_blur {
            severe.extend_from_slice(&an.visual.blurs);
        }
        if !severe.is_empty() {
            k = subtract(&k, &merge(&severe, 0.0));
        }
        k
    } else {
        an.kind = ClipKind::Broll;
        let a = s.broll_trim;
        let b = dur - s.broll_trim;
        let mut k = if b - a > s.min_segment {
            vec![(a, b)]
        } else {
            vec![(0.0, dur)]
        };
        if s.remove_blur {
            k = subtract(&k, &an.visual.blurs);
        }
        let mut junk = Vec::new();
        if s.remove_shaky {
            junk.extend_from_slice(&an.visual.shakes);
        }
        if s.remove_unpurpose {
            junk.extend_from_slice(&an.visual.overexposed);
            junk.extend_from_slice(&an.visual.dark);
            junk.extend_from_slice(&an.visual.finger_covered);
            junk.extend_from_slice(&an.visual.flat_empty);
        }
        if !junk.is_empty() {
            let merged_junk = merge(&junk, 0.0);
            k = subtract(&k, &merged_junk);
            k = prune_orphans(
                k,
                &merged_junk,
                dur,
                s.broll_trim,
                s.broll_orphan,
                s.broll_tail_orphan,
            );
        }
        k
    };

    if s.remove_black && !an.blacks.is_empty() {
        keep = subtract(&keep, &an.blacks);
    }

    let min_seg = if an.kind == ClipKind::Speech && has_asr_words {
        s.min_segment.min(0.20)
    } else {
        s.min_segment
    };

    an.keep = merge(&keep, 0.0)
        .into_iter()
        .filter(|&(a, b)| b - a >= min_seg)
        .collect();

    if an.keep.is_empty() {
        an.kind = ClipKind::Dropped;
        if an.note.is_empty() {
            an.note = "tidak ada bagian yang layak".to_string();
        }
    }
}

#[cfg(test)]
mod stockshot_tests {
    use super::*;
    use crate::rational::Rational;

    fn take() -> ClipAnalysis {
        ClipAnalysis::new(Clip {
            path: "stock.mp4".into(),
            file_size: 0,
            duration: 9.6,
            has_video: true,
            has_audio: true,
            width: 1920,
            height: 1080,
            fps: Rational::from_int(25),
            timecode_start: 0.0,
            creation_time: None,
            audio_channels: 2,
            codec_name: None,
        })
    }

    #[test]
    fn stockshot_keeps_ambient_gaps_and_leaves_silence_mode_unchanged() {
        let mut clip = take();
        clip.silences = vec![(0.0, 2.0), (2.4, 7.0), (7.4, 9.6)];
        let mut settings = Settings::default();
        classify_and_finalize(&mut clip, &settings);
        assert_eq!(clip.kind, ClipKind::Speech);
        assert_eq!(clip.keep.len(), 2);
        settings.engine = TranscribeEngine::Stockshot;
        classify_and_finalize(&mut clip, &settings);
        assert_eq!(clip.kind, ClipKind::Broll);
        assert_eq!(clip.keep, vec![(0.3, 9.6 - 0.3)]);
    }

    #[test]
    fn stockshot_picks_longest_clean_run_without_bridging_bad_frames() {
        let mut clip = take();
        let settings = Settings { engine: TranscribeEngine::Stockshot, ..Settings::default() };
        clip.blacks = vec![(3.5, 4.0)];
        clip.visual.shakes = vec![(8.7, 9.6)];
        classify_and_finalize(&mut clip, &settings);
        assert_eq!(clip.keep, vec![(4.0, 8.7)]);
        clip.visual.blurs = vec![(2.0, 7.5)];
        classify_and_finalize(&mut clip, &settings);
        assert!(clip.keep.is_empty());
        assert_eq!(clip.kind, ClipKind::Dropped);
    }

    #[test]
    fn early_swing_requires_sustained_motion() {
        let mut delta = [8.0; 40];
        delta[28..].copy_from_slice(&[
            19.0, 21.0, 24.0, 31.0, 37.0, 35.0, 44.0, 30.0, 20.0, 19.0, 15.0, 14.0,
        ]);
        assert!(stop_swing(&delta, 6.0, 6.8).unwrap().0 < 4.7);
        delta[35..].fill(5.0);
        assert!(stop_swing(&delta, 6.0, 6.8).is_none());
    }

    #[test]
    fn stop_swing_distinguishes_late_burst_from_pan_or_flash() {
        let mut delta = [3.0; 34];
        delta[32] = 41.0;
        assert_eq!(stop_swing(&delta, 6.0, 5.76), None);
        delta[31] = 32.0;
        delta[33] = 21.0;
        let (cut, end) = stop_swing(&delta, 6.0, 5.76).unwrap();
        assert!((5.0..5.3).contains(&cut));
        assert_eq!(end, 5.76);
        assert_eq!(stop_swing(&[31.0; 34], 6.0, 5.76), None);
        assert_eq!(stop_swing(&[], 6.0, 0.0), None);
    }

    #[test]
    fn start_swing_detects_camera_raise_and_ignores_flash_or_pan() {
        let mut delta = [3.0; 34];
        delta[1] = 41.0;
        assert_eq!(start_swing(&delta, 6.0, 5.76), None);
        delta[0] = 24.0;
        delta[1] = 35.0;
        delta[2] = 28.0;
        let (st, end) = start_swing(&delta, 6.0, 5.76).unwrap();
        assert_eq!(st, 0.0);
        assert!((0.4..1.0).contains(&end));
        assert_eq!(start_swing(&[31.0; 34], 6.0, 5.76), None);
    }

    #[test]
    fn silence_mode_enforces_min_segment_while_asr_allows_short_words() {
        let mut clip = take();
        clip.clip.duration = 5.0;
        clip.silences = vec![(0.0, 1.0), (1.25, 3.0), (3.30, 5.0)];
        let settings = Settings {
            engine: TranscribeEngine::Silence,
            pad_before: 0.0,
            pad_after: 0.0,
            min_segment: 0.35,
            ..Settings::default()
        };
        classify_and_finalize(&mut clip, &settings);
        assert_eq!(clip.kind, ClipKind::Dropped);
        assert!(clip.keep.is_empty());

        let mut asr_clip = take();
        asr_clip.clip.duration = 5.0;
        asr_clip.words = vec![crate::speech::Word {
            start: 1.0,
            end: 1.25,
            text: "Ya".into(),
            speaker: None,
            status: WordStatus::Keep,
            audio_rescued: false,
        }];
        let mut asr_settings = settings;
        asr_settings.engine = TranscribeEngine::Gemini;
        classify_and_finalize(&mut asr_clip, &asr_settings);
        assert_eq!(asr_clip.kind, ClipKind::Speech);
        assert_eq!(asr_clip.keep.len(), 1);
    }
}
