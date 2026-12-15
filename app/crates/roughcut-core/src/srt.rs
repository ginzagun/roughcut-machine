//! Speaker-aware SRT subtitle generation mapped onto output timeline.

use crate::analyze::ClipAnalysis;
use crate::rational::Rational;
use crate::render::Segment;
use crate::speech::WordStatus;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SrtCue {
    pub index: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub display_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

pub fn format_speaker_label(spk: Option<&str>) -> Option<String> {
    let s = spk?.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(rest) = s.strip_prefix("spk_").or_else(|| s.strip_prefix("SPK_")) {
        if rest.chars().all(|c| c.is_ascii_digit()) && !rest.is_empty() {
            return Some(format!("Speaker {rest}"));
        }
    }
    Some(s.to_string())
}

fn srt_ts(t: f64) -> String {
    let ms_total = (t.max(0.0) * 1000.0).round() as i64;
    let h = ms_total / 3_600_000;
    let rem = ms_total % 3_600_000;
    let m = rem / 60_000;
    let rem = rem % 60_000;
    let s = rem / 1000;
    let ms = rem % 1000;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

pub fn build_srt_cues(
    segments: &[Segment],
    analyses: &[ClipAnalysis],
    fps: Rational,
    max_chars: usize,
    max_dur: f64,
) -> Vec<SrtCue> {
    struct Item {
        start: f64,
        end: f64,
        text: String,
        brk: bool,
        speaker: Option<String>,
    }

    let mut items: Vec<Item> = Vec::new();
    let mut off = 0.0f64;
    let mut speakers_seen: HashSet<String> = HashSet::new();

    for seg in segments {
        let seg_dur = seg.frames as f64 / fps.as_f64();
        let a = seg.start;
        let b = seg.start + seg_dur;
        let mut prev_end: Option<f64> = None;
        let mut prev_spk: Option<String> = None;

        for w in &analyses[seg.clip_idx].words {
            if w.status != WordStatus::Keep || w.text.trim().is_empty() {
                continue;
            }
            let mid = (w.start + w.end) / 2.0;
            if a <= mid && mid < b {
                let spk = format_speaker_label(w.speaker.as_deref());
                if let Some(ref lbl) = spk {
                    speakers_seen.insert(lbl.clone());
                }
                let spk_changed = match (&spk, &prev_spk) {
                    (Some(s1), Some(s2)) => s1 != s2,
                    _ => false,
                };
                let brk = prev_end.map(|pe| (w.start - pe) > 0.35).unwrap_or(true) || spk_changed;
                items.push(Item {
                    start: off + (w.start - a).max(0.0),
                    end: off + w.end.min(b) - a,
                    text: w.text.trim().to_string(),
                    brk,
                    speaker: spk.clone(),
                });
                prev_end = Some(w.end);
                prev_spk = spk;
            }
        }
        off += seg_dur;
    }

    if items.is_empty() {
        return Vec::new();
    }

    struct Draft {
        start: f64,
        end: f64,
        text: String,
        speaker: Option<String>,
    }

    let mut drafts: Vec<Draft> = Vec::new();
    let mut cur: Option<Draft> = None;

    for it in items {
        let flush_now = if let Some(ref c) = cur {
            let trimmed = c.text.trim_end();
            let ends_sent = trimmed.ends_with('.') || trimmed.ends_with('?') || trimmed.ends_with('!');
            it.brk
                || ends_sent
                || (c.text.chars().count() + 1 + it.text.chars().count()) > max_chars
                || (it.end - c.start) > max_dur
        } else {
            false
        };

        if flush_now {
            if let Some(c) = cur.take() {
                drafts.push(c);
            }
        }

        if let Some(ref mut c) = cur {
            c.end = it.end;
            c.text.push(' ');
            c.text.push_str(&it.text);
            if c.speaker.is_none() {
                c.speaker = it.speaker;
            }
        } else {
            cur = Some(Draft {
                start: it.start,
                end: it.end,
                text: it.text,
                speaker: it.speaker,
            });
        }
    }
    if let Some(c) = cur {
        drafts.push(c);
    }

    let multi_speaker = speakers_seen.len() > 1;
    drafts
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            let end_t = c.end.max(c.start + 0.3);
            let raw = c.text.trim().to_string();
            let display = match (&c.speaker, multi_speaker) {
                (Some(spk), true) => format!("[{spk}] {raw}"),
                _ => raw.clone(),
            };
            SrtCue {
                index: i + 1,
                start: (c.start * 1000.0).round() / 1000.0,
                end: (end_t * 1000.0).round() / 1000.0,
                text: raw,
                display_text: display,
                speaker: c.speaker,
            }
        })
        .collect()
}

pub fn write_srt(
    segments: &[Segment],
    analyses: &[ClipAnalysis],
    fps: Rational,
    out: &Path,
) -> std::io::Result<Option<(PathBuf, Vec<SrtCue>)>> {
    let cues = build_srt_cues(segments, analyses, fps, 42, 3.5);
    if cues.is_empty() {
        return Ok(None);
    }
    let blocks: Vec<String> = cues
        .iter()
        .map(|c| {
            format!(
                "{}\n{} --> {}\n{}\n",
                c.index,
                srt_ts(c.start),
                srt_ts(c.end),
                c.display_text
            )
        })
        .collect();
    fs::write(out, blocks.join("\n"))?;
    Ok(Some((out.to_path_buf(), cues)))
}
