//! Markdown and JSON summary report with storage, duration, retakes, and visual cuts.

use crate::analyze::{ClipAnalysis, ClipKind, Settings};
use crate::dedup::SkippedDuplicate;
use crate::intervals::Interval;
use crate::speech::{RetakeMatch, WordStatus};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormatInfo {
    pub width: i32,
    pub height: i32,
    pub fps: f64,
    pub encoder: String,
    pub orientation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipReport {
    pub file: String,
    pub kind: ClipKind,
    pub note: String,
    pub duration: f64,
    pub kept: f64,
    pub removed_words: BTreeMap<String, Vec<String>>,
    pub black: Vec<Interval>,
    pub blur: Vec<Interval>,
    pub shaky: Vec<Interval>,
    pub overexposed: Vec<Interval>,
    pub dark: Vec<Interval>,
    pub finger_covered: Vec<Interval>,
    pub flat_empty: Vec<Interval>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineReport {
    pub version: &'static str,
    pub name: String,
    pub engine: String,
    pub output_dir: PathBuf,
    pub format: FormatInfo,
    pub duration_in: f64,
    pub duration_out: f64,
    pub duration_saved_pct: f64,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub bytes_saved_pct: f64,
    pub duplicates_removed: usize,
    pub duplicates: Vec<SkippedDuplicate>,
    pub retakes: Vec<RetakeMatch>,
    pub segments: usize,
    pub outputs: BTreeMap<String, PathBuf>,
    pub settings: Settings,
    pub elapsed_s: f64,
    pub clips: Vec<ClipReport>,
}

pub fn fmt_bytes(b: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let bf = b as f64;
    if bf >= GB {
        format!("{:.2} GB", bf / GB)
    } else if bf >= MB {
        format!("{:.1} MB", bf / MB)
    } else if bf >= KB {
        format!("{:.0} KB", bf / KB)
    } else {
        format!("{b} B")
    }
}

fn fmt_dur(t: f64) -> String {
    if t > 0.0 && t < 10.0 {
        return format!("0:{t:04.1}");
    }
    let total = t.round() as i64;
    let m = total / 60;
    let s = total % 60;
    format!("{m}:{s:02}")
}

fn fmt_ranges(iv: &[Interval]) -> String {
    iv.iter()
        .map(|&(a, b)| format!("{}–{}", fmt_dur(a), fmt_dur(b)))
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn build_clip_report(an: &ClipAnalysis) -> ClipReport {
    let kept: f64 = an.keep.iter().map(|&(a, b)| b - a).sum();
    let mut rem: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for w in &an.words {
        if w.status == WordStatus::Keep {
            continue;
        }
        let key = match w.status {
            WordStatus::Filler => "filler",
            WordStatus::Stutter => "stutter",
            WordStatus::Retake => "retake",
            WordStatus::Hallucination => "hallucination",
            WordStatus::Keep => continue,
        };
        rem.entry(key.to_string()).or_default().push(w.text.clone());
    }
    ClipReport {
        file: an
            .clip
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string(),
        kind: an.kind,
        note: an.note.clone(),
        duration: (an.clip.duration * 100.0).round() / 100.0,
        kept: (kept * 100.0).round() / 100.0,
        removed_words: rem,
        black: an.blacks.clone(),
        blur: an.visual.blurs.clone(),
        shaky: an.visual.shakes.clone(),
        overexposed: an.visual.overexposed.clone(),
        dark: an.visual.dark.clone(),
        finger_covered: an.visual.finger_covered.clone(),
        flat_empty: an.visual.flat_empty.clone(),
    }
}

pub fn render_markdown(r: &PipelineReport) -> String {
    let mut lines = vec![
        format!("# Roughcut v2 — {}", r.name),
        String::new(),
        format!(
            "- Durasi: **{} → {}** (hemat {:.1}%)",
            fmt_dur(r.duration_in),
            fmt_dur(r.duration_out),
            r.duration_saved_pct
        ),
    ];
    if r.bytes_out > 0 {
        lines.push(format!(
            "- Ukuran Storage: **{} → {}** (hemat {:.1}%)",
            fmt_bytes(r.bytes_in),
            fmt_bytes(r.bytes_out),
            r.bytes_saved_pct
        ));
    } else {
        lines.push(format!("- Total Input: **{}** (tanpa render MP4)", fmt_bytes(r.bytes_in)));
    }
    lines.push(format!(
        "- Segmen: {} · Format: {}x{} @ {:.3}fps · Codec: {} · Engine: {}",
        r.segments, r.format.width, r.format.height, r.format.fps, r.format.encoder, r.engine
    ));
    lines.push(format!(
        "- Duplikat dibuang: {} file · Waktu proses: {:.1}s",
        r.duplicates_removed, r.elapsed_s
    ));
    lines.push(String::new());

    if !r.duplicates.is_empty() {
        lines.push("## File Duplikat Dibuang".to_string());
        lines.push(String::new());
        for d in &r.duplicates {
            let p = d.path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let orig = d.duplicate_of.file_name().and_then(|n| n.to_str()).unwrap_or("");
            lines.push(format!(
                "- `{p}` ({}, {}) — duplikat dari `{orig}`",
                d.kind,
                fmt_bytes(d.bytes)
            ));
        }
        lines.push(String::new());
    }

    lines.push("## Per Klip".to_string());
    lines.push(String::new());
    for c in &r.clips {
        let kind_str = match c.kind {
            ClipKind::Speech => "bicara",
            ClipKind::Broll => "b-roll",
            ClipKind::Dropped => "dibuang",
        };
        let note = if c.note.is_empty() {
            String::new()
        } else {
            format!(" ({})", c.note)
        };
        lines.push(format!(
            "**{}** — {}, {} → {}{}",
            c.file,
            kind_str,
            fmt_dur(c.duration),
            fmt_dur(c.kept),
            note
        ));
        for (k, v) in &c.removed_words {
            let joined: String = v.iter().filter(|x| !x.is_empty()).cloned().collect::<Vec<_>>().join(", ");
            let preview: String = joined.chars().take(300).collect();
            lines.push(format!("- {k}: {}", if preview.is_empty() { v.len().to_string() } else { preview }));
        }
        if !c.black.is_empty() {
            lines.push(format!("- layar hitam/blank dibuang: {}", fmt_ranges(&c.black)));
        }
        if !c.blur.is_empty() {
            lines.push(format!("- blur dibuang: {}", fmt_ranges(&c.blur)));
        }
        if !c.shaky.is_empty() {
            lines.push(format!("- goyang/diayun dibuang: {}", fmt_ranges(&c.shaky)));
        }
        if !c.overexposed.is_empty() {
            lines.push(format!("- terlalu silau (overexposed) dibuang: {}", fmt_ranges(&c.overexposed)));
        }
        if !c.dark.is_empty() {
            lines.push(format!("- terlalu gelap/tertutup dibuang: {}", fmt_ranges(&c.dark)));
        }
        if !c.finger_covered.is_empty() {
            lines.push(format!("- lensa tertutup jari dibuang: {}", fmt_ranges(&c.finger_covered)));
        }
        if !c.flat_empty.is_empty() {
            lines.push(format!("- shot polos tanpa objek dibuang: {}", fmt_ranges(&c.flat_empty)));
        }
        lines.push(String::new());
    }

    if !r.retakes.is_empty() {
        lines.push("## Retake Terdeteksi (Take Awal Dibuang)".to_string());
        lines.push(String::new());
        for rt in &r.retakes {
            lines.push(format!("- ✂ \"{}\" → ✓ \"{}\" ({:.2})", rt.dropped, rt.kept, rt.score));
        }
        lines.push(String::new());
    }

    lines.join("\n")
}
