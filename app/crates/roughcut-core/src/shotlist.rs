//! Headless-editing Shotlist generator (*_shotlist.json + *_shotlist.md).

use crate::analyze::{ClipAnalysis, ClipKind, VisualStats};
use crate::rational::Rational;
use crate::render::Segment;
use crate::report::FormatInfo;
use crate::speech::WordStatus;
use crate::srt::{format_speaker_label, SrtCue};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct ShotVisual {
    pub width: i32,
    pub height: i32,
    pub orientation: String,
    pub sharpness: f64,
    pub brightness: f64,
    pub motion_level: String,
    pub has_audio: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShotEntry {
    pub shot_id: String,
    pub out_start: f64,
    pub out_end: f64,
    pub out_tc_start: String,
    pub out_tc_end: String,
    pub duration: f64,
    pub frames: i64,
    pub src_file: String,
    pub src_path: String,
    pub src_start: f64,
    pub src_end: f64,
    pub src_fps: f64,
    pub src_resolution: String,
    pub kind: ClipKind,
    pub speakers: Vec<String>,
    pub transcript: String,
    pub srt_cues: Vec<usize>,
    pub visual: ShotVisual,
    pub suggested_role: String,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ScriptBlock {
    pub block_id: String,
    pub speaker: Option<String>,
    pub out_start: f64,
    pub out_end: f64,
    pub shot_ids: Vec<String>,
    pub srt_cues: Vec<usize>,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShotlistSummary {
    pub duration_in: f64,
    pub duration_out: f64,
    pub saved_pct: f64,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub bytes_saved_pct: f64,
    pub duplicates_removed: usize,
}

#[derive(Debug, Serialize)]
pub struct ShotlistDocument {
    pub schema_version: &'static str,
    pub name: String,
    pub roughcut_video: Option<PathBuf>,
    pub srt_file: Option<PathBuf>,
    pub fcpxml_file: Option<PathBuf>,
    pub format: FormatInfo,
    pub summary: ShotlistSummary,
    pub shots: Vec<ShotEntry>,
    pub script_blocks: Vec<ScriptBlock>,
}

fn tc_dot(t: f64) -> String {
    let ms_total = (t.max(0.0) * 1000.0).round() as i64;
    let h = ms_total / 3_600_000;
    let rem = ms_total % 3_600_000;
    let m = rem / 60_000;
    let rem = rem % 60_000;
    let s = rem / 1000;
    let ms = rem % 1000;
    format!("{h:02}:{m:02}:{s:02}.{ms:03}")
}

fn orientation_label(w: i32, h: i32) -> String {
    if w > h {
        "horizontal".to_string()
    } else if h > w {
        "vertical".to_string()
    } else {
        "square".to_string()
    }
}

fn suggest_role(kind: ClipKind, dur: f64, motion_level: &str, speakers: &[String]) -> String {
    if kind == ClipKind::Speech {
        if speakers.len() > 1 || dur >= 4.0 {
            return "interview".to_string();
        }
        return "narration".to_string();
    }
    if motion_level == "static" {
        "broll_detail".to_string()
    } else if dur >= 4.0 {
        "broll_establishing".to_string()
    } else {
        "broll_action".to_string()
    }
}

fn window_stats(stats: &VisualStats, a: f64, b: f64) -> (f64, f64, String) {
    let wins: Vec<_> = stats
        .windows
        .iter()
        .filter(|w| w.t1 > a && w.t0 < b)
        .collect();
    let (sharp, bright, mot) = if !wins.is_empty() {
        let n = wins.len() as f64;
        (
            wins.iter().map(|w| w.sharpness).sum::<f64>() / n,
            wins.iter().map(|w| w.brightness).sum::<f64>() / n,
            wins.iter().map(|w| w.motion).sum::<f64>() / n,
        )
    } else {
        (stats.avg_sharpness, stats.avg_brightness, stats.avg_motion)
    };
    let mlevel = if mot < 0.6 {
        "static"
    } else if mot < 2.5 {
        "smooth"
    } else {
        "dynamic"
    };
    (
        (sharp * 10.0).round() / 10.0,
        (bright * 10.0).round() / 10.0,
        mlevel.to_string(),
    )
}

pub fn write_shotlist(
    segments: &[Segment],
    analyses: &[ClipAnalysis],
    fps: Rational,
    srt_cues: &[SrtCue],
    out_dir: &Path,
    name: &str,
    fmt_info: &FormatInfo,
    summary: &ShotlistSummary,
    outputs: &BTreeMap<String, PathBuf>,
) -> std::io::Result<(PathBuf, PathBuf)> {
    let mut shots = Vec::with_capacity(segments.len());
    let mut script_blocks: Vec<ScriptBlock> = Vec::new();
    let mut off = 0.0f64;

    for (idx, seg) in segments.iter().enumerate() {
        let an = &analyses[seg.clip_idx];
        let clip = &an.clip;
        let dur = seg.frames as f64 / fps.as_f64();
        let out_start = (off * 1000.0).round() / 1000.0;
        let out_end = ((off + dur) * 1000.0).round() / 1000.0;
        let src_start = (seg.start * 1000.0).round() / 1000.0;
        let src_end = ((seg.start + dur) * 1000.0).round() / 1000.0;
        off += dur;

        let seg_words: Vec<_> = an
            .words
            .iter()
            .filter(|w| {
                w.status == WordStatus::Keep && {
                    let mid = (w.start + w.end) / 2.0;
                    mid >= src_start && mid < src_end
                }
            })
            .collect();

        let transcript = seg_words
            .iter()
            .map(|w| w.text.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ");

        let mut speakers: Vec<String> = Vec::new();
        for w in &seg_words {
            if let Some(lbl) = format_speaker_label(w.speaker.as_deref()) {
                if !speakers.contains(&lbl) {
                    speakers.push(lbl);
                }
            }
        }

        let matched_cues: Vec<usize> = srt_cues
            .iter()
            .filter(|c| {
                let mid = (c.start + c.end) / 2.0;
                mid >= out_start - 0.05 && mid <= out_end + 0.05
            })
            .map(|c| c.index)
            .collect();

        let (sharp, bright, mlevel) = window_stats(&an.visual.stats, src_start, src_end);
        let shot_id = format!("S{:03}", idx + 1);
        let role = suggest_role(an.kind, dur, &mlevel, &speakers);
        let src_file = clip
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("clip")
            .to_string();

        shots.push(ShotEntry {
            shot_id: shot_id.clone(),
            out_start,
            out_end,
            out_tc_start: tc_dot(out_start),
            out_tc_end: tc_dot(out_end),
            duration: (dur * 1000.0).round() / 1000.0,
            frames: seg.frames,
            src_file,
            src_path: clip.path.display().to_string(),
            src_start,
            src_end,
            src_fps: (clip.fps.as_f64() * 1000.0).round() / 1000.0,
            src_resolution: format!("{}x{}", clip.width, clip.height),
            kind: an.kind,
            speakers: speakers.clone(),
            transcript: transcript.clone(),
            srt_cues: matched_cues.clone(),
            visual: ShotVisual {
                width: clip.width,
                height: clip.height,
                orientation: orientation_label(clip.width, clip.height),
                sharpness: sharp,
                brightness: bright,
                motion_level: mlevel,
                has_audio: clip.has_audio,
            },
            suggested_role: role,
            notes: if !an.note.is_empty() {
                an.note.clone()
            } else if an.kind == ClipKind::Broll {
                "b-roll visual".to_string()
            } else {
                String::new()
            },
        });

        if an.kind == ClipKind::Speech && !transcript.is_empty() {
            let main_spk = if speakers.len() == 1 {
                Some(speakers[0].clone())
            } else if speakers.is_empty() {
                None
            } else {
                Some(speakers.join(", "))
            };
            let append_last = script_blocks
                .last()
                .map(|b| b.speaker == main_spk && (out_start - b.out_end) <= 1.2)
                .unwrap_or(false);
            if append_last {
                let blk = script_blocks.last_mut().unwrap();
                blk.out_end = out_end;
                blk.shot_ids.push(shot_id);
                for ci in matched_cues {
                    if !blk.srt_cues.contains(&ci) {
                        blk.srt_cues.push(ci);
                    }
                }
                if !blk.text.is_empty() {
                    blk.text.push(' ');
                }
                blk.text.push_str(&transcript);
            } else {
                let bid = format!("B{:03}", script_blocks.len() + 1);
                script_blocks.push(ScriptBlock {
                    block_id: bid,
                    speaker: main_spk,
                    out_start,
                    out_end,
                    shot_ids: vec![shot_id],
                    srt_cues: matched_cues,
                    text: transcript,
                });
            }
        }
    }

    let doc = ShotlistDocument {
        schema_version: "2.0",
        name: name.to_string(),
        roughcut_video: outputs.get("video").cloned(),
        srt_file: outputs.get("srt").cloned(),
        fcpxml_file: outputs.get("fcpxml").cloned(),
        format: fmt_info.clone(),
        summary: summary.clone(),
        shots,
        script_blocks,
    };

    let json_path = out_dir.join(format!("{name}_shotlist.json"));
    let md_path = out_dir.join(format!("{name}_shotlist.md"));

    fs::write(
        &json_path,
        serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".into()),
    )?;

    let vid_line = match &doc.roughcut_video {
        Some(p) => format!("- Video Roughcut: `{}`", p.file_name().and_then(|n| n.to_str()).unwrap_or("")),
        None => "- Video Roughcut: *(tidak dirender)*".to_string(),
    };
    let srt_line = match &doc.srt_file {
        Some(p) => format!("- Subtitle SRT: `{}`", p.file_name().and_then(|n| n.to_str()).unwrap_or("")),
        None => "- Subtitle SRT: *(tidak ada)*".to_string(),
    };

    let mut md = vec![
        format!("# Shotlist — {name}"),
        String::new(),
        vid_line,
        srt_line,
        format!(
            "- Format: {}x{} @ {:.3}fps ({})",
            fmt_info.width, fmt_info.height, fmt_info.fps, fmt_info.encoder
        ),
        format!(
            "- Total Shot: {} · Durasi Out: {:.2}s",
            doc.shots.len(),
            summary.duration_out
        ),
        String::new(),
        "## Daftar Shot".to_string(),
        String::new(),
        "| Shot | Timeline | Durasi | Tipe | Role | Pembicara | SRT | Sumber | Transkrip / Catatan Visual |"
            .to_string(),
        "|---|---|---|---|---|---|---|---|---|".to_string(),
    ];

    for s in &doc.shots {
        let spk = if s.speakers.is_empty() {
            "-".to_string()
        } else {
            s.speakers.join(", ")
        };
        let cues = if s.srt_cues.is_empty() {
            "-".to_string()
        } else {
            s.srt_cues
                .iter()
                .map(|c| format!("#{c}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let kind_str = match s.kind {
            ClipKind::Speech => "speech",
            ClipKind::Broll => "broll",
            ClipKind::Dropped => "dropped",
        };
        let raw_desc = if !s.transcript.is_empty() {
            s.transcript.clone()
        } else {
            format!("[{}, {}]", s.visual.motion_level, s.visual.orientation)
        };
        let desc: String = raw_desc
            .replace('|', "\\|")
            .replace('\n', " ")
            .chars()
            .take(180)
            .collect();
        let src_ref = format!("{} ({:.1}–{:.1}s)", s.src_file, s.src_start, s.src_end);
        md.push(format!(
            "| {} | {}–{} | {:.1}s | {kind_str} | {} | {spk} | {cues} | {src_ref} | {desc} |",
            s.shot_id, s.out_tc_start, s.out_tc_end, s.duration, s.suggested_role
        ));
    }

    if !doc.script_blocks.is_empty() {
        md.push(String::new());
        md.push("## Naskah / Transkrip Utuh (Berurutan)".to_string());
        md.push(String::new());
        for b in &doc.script_blocks {
            let spk_tag = match &b.speaker {
                Some(sp) => format!("**[{sp}]** "),
                None => String::new(),
            };
            let refs = b.shot_ids.join(", ");
            md.push(format!(
                "- `{}–{}` ({refs}): {spk_tag}{}",
                tc_dot(b.out_start),
                tc_dot(b.out_end),
                b.text
            ));
        }
    }

    fs::write(&md_path, md.join("\n") + "\n")?;
    Ok((json_path, md_path))
}
