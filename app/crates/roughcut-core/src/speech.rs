//! Speech intelligence: word timestamps, silence-bleed refinement, filler/stutter/retake removal.

use crate::analyze::{speech_regions, ClipAnalysis, Settings};
use crate::intervals::{merge, subtract, Interval};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WordStatus {
    Keep,
    Filler,
    Stutter,
    Retake,
    Hallucination,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Word {
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    #[serde(default = "default_keep")]
    pub status: WordStatus,
    #[serde(default)]
    pub audio_rescued: bool,
}

fn default_keep() -> WordStatus {
    WordStatus::Keep
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetakeMatch {
    pub dropped: String,
    pub kept: String,
    pub score: f64,
}

fn sent_end_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"[.!?…]['"”)]*$"#).unwrap())
}

fn filler_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^(e+h*m*|e+m+|a+h*|a{2,}|u+h*m*|u+m+|h+m+|m{2,}|hm+|uh+|eh+|ehm+|anu)$")
            .unwrap()
    })
}

pub fn norm(t: &str) -> String {
    let lower = t.to_lowercase();
    let cleaned: String = lower
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace() || *c == '_' || *c == '-')
        .collect();
    cleaned.trim().to_string()
}

pub fn is_filler(t: &str) -> bool {
    let n = norm(t).replace('-', "");
    !n.is_empty() && filler_re().is_match(&n)
}

/// Trim word timestamps that bleed into silence; flag hallucinations inside long silence (>= 0.8s).
pub fn refine_words(words: &mut [Word], silences: &[Interval]) {
    for w in words.iter_mut() {
        let mut ws = w.start;
        let mut we = w.end;
        for &(s, e) in silences {
            if e <= ws || s >= we {
                continue;
            }
            if s <= ws && e >= we {
                if e - s >= 0.8 {
                    w.status = WordStatus::Hallucination;
                }
                break;
            }
            if s <= ws && ws < e && e < we {
                ws = e;
            } else if ws < s && s < we && we <= e {
                we = s;
            } else if ws < s && e < we {
                if s - ws >= we - e {
                    we = s;
                } else {
                    ws = e;
                }
            }
        }
        if we - ws >= 0.04 {
            w.start = ws;
            w.end = we;
        }
    }
}

pub fn mark_fillers(words: &mut [Word], remove_fillers: bool, remove_stutter: bool) {
    if !remove_fillers {
        return;
    }
    for w in words.iter_mut() {
        if w.status == WordStatus::Keep && is_filler(&w.text) {
            w.status = WordStatus::Filler;
        }
    }
    if remove_stutter {
        let live_indices: Vec<usize> = words
            .iter()
            .enumerate()
            .filter_map(|(i, w)| (w.status == WordStatus::Keep).then_some(i))
            .collect();
        for pair in live_indices.windows(2) {
            let ia = pair[0];
            let ib = pair[1];
            let na = norm(&words[ia].text);
            let nb = norm(&words[ib].text);
            if na.chars().count() >= 2 && na == nb && (words[ib].start - words[ia].end) < 0.4 {
                words[ia].status = WordStatus::Stutter;
            }
        }
    }
}

/// Similarity ratio matching Python difflib.SequenceMatcher (2 * M / (len_a + len_b)) over LCS.
pub fn token_similarity(a: &[String], b: &[String]) -> f64 {
    let n = a.len();
    let m = b.len();
    if n == 0 && m == 0 {
        return 1.0;
    }
    if n == 0 || m == 0 {
        return 0.0;
    }
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if a[i] == b[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    let matches = dp[0][0];
    (2.0 * matches as f64) / ((n + m) as f64)
}

#[derive(Debug)]
struct Phrase {
    clip_idx: usize,
    word_indices: Vec<usize>,
    gstart: f64,
    gend: f64,
    tokens: Vec<String>,
    ended: bool,
    text: String,
}

fn build_phrases(analyses: &[ClipAnalysis], gap: f64) -> Vec<Phrase> {
    let mut phrases: Vec<Phrase> = Vec::new();
    let mut offset = 0.0f64;

    for (ci, an) in analyses.iter().enumerate() {
        if matches!(an.kind, crate::analyze::ClipKind::Dropped) {
            continue;
        }
        let mut cur_indices: Vec<usize> = Vec::new();
        let mut cur_gstart = 0.0;
        let mut cur_gend = 0.0;

        let flush = |indices: &mut Vec<usize>, gs: f64, ge: f64, out: &mut Vec<Phrase>| {
            if indices.is_empty() {
                return;
            }
            let tokens: Vec<String> = indices
                .iter()
                .map(|&wi| norm(&an.words[wi].text))
                .filter(|t| !t.is_empty())
                .collect();
            let last_txt = an.words[*indices.last().unwrap()].text.trim();
            let ended = last_txt.ends_with('.') || last_txt.ends_with('?') || last_txt.ends_with('!');
            let text = indices
                .iter()
                .map(|&wi| an.words[wi].text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            out.push(Phrase {
                clip_idx: ci,
                word_indices: std::mem::take(indices),
                gstart: gs,
                gend: ge,
                tokens,
                ended,
                text,
            });
        };

        for (wi, w) in an.words.iter().enumerate() {
            if w.status != WordStatus::Keep {
                continue;
            }
            let start_new = if cur_indices.is_empty() {
                true
            } else {
                let prev_w = &an.words[*cur_indices.last().unwrap()];
                let prev_txt = prev_w.text.trim();
                (w.start - prev_w.end) > gap
                    || prev_txt.ends_with('.')
                    || prev_txt.ends_with('?')
                    || prev_txt.ends_with('!')
            };
            if start_new && !cur_indices.is_empty() {
                flush(&mut cur_indices, cur_gstart, cur_gend, &mut phrases);
            }
            if cur_indices.is_empty() {
                cur_gstart = offset + w.start;
            }
            cur_indices.push(wi);
            cur_gend = offset + w.end;
        }
        flush(&mut cur_indices, cur_gstart, cur_gend, &mut phrases);
        offset += an.clip.duration;
    }

    phrases
}

/// Earlier phrase that is a near-copy / false start of a later one = retake -> drop earlier.
pub fn mark_retakes(analyses: &mut [ClipAnalysis], s: &Settings) -> Vec<RetakeMatch> {
    if !s.remove_retakes {
        return Vec::new();
    }
    let phrases = build_phrases(analyses, 0.6);
    let mut found = Vec::new();

    for i in 0..phrases.len() {
        let a = &phrases[i];
        if a.tokens.len() < 2 {
            continue;
        }
        let max_j = phrases.len().min(i + 1 + s.retake_lookahead);
        for j in (i + 1)..max_j {
            let b = &phrases[j];
            if b.gstart - a.gend > s.retake_window {
                break;
            }
            if b.tokens.len() < 2 {
                continue;
            }
            let full = token_similarity(&a.tokens, &b.tokens);
            let allow_prefix =
                a.tokens.len() <= b.tokens.len() && !(a.tokens.len() == 2 && a.ended && j > i + 1);
            let prefix = if allow_prefix {
                token_similarity(&a.tokens, &b.tokens[..a.tokens.len()])
            } else {
                0.0
            };
            let best = full.max(prefix);
            if best >= s.retake_threshold {
                for &wi in &a.word_indices {
                    analyses[a.clip_idx].words[wi].status = WordStatus::Retake;
                }
                found.push(RetakeMatch {
                    dropped: a.text.clone(),
                    kept: b.text.clone(),
                    score: (best * 100.0).round() / 100.0,
                });
                break;
            }
        }
    }
    found
}

pub fn speech_keep(words: &[Word], dur: f64, s: &Settings) -> Vec<Interval> {
    let mut live: Vec<&Word> = words
        .iter()
        .filter(|w| w.status == WordStatus::Keep)
        .collect();
    if live.is_empty() {
        return Vec::new();
    }
    live.sort_by(|a, b| a.start.total_cmp(&b.start));

    let raw_cuts: Vec<Interval> = words
        .iter()
        .filter(|w| matches!(w.status, WordStatus::Filler | WordStatus::Stutter | WordStatus::Retake))
        .map(|w| (w.start, w.end))
        .collect();
    let live_ivs: Vec<Interval> = live.iter().map(|w| (w.start, w.end)).collect();
    let cuts = subtract(&merge(&raw_cuts, 0.0), &live_ivs);

    let mut groups: Vec<(f64, f64)> = Vec::new();
    let mut prev: Option<&Word> = None;

    for w in live {
        let has_cut = if let Some(&(_, last_end)) = groups.last() {
            cuts.iter().any(|&(c, d)| c < w.start && d > last_end)
        } else {
            false
        };
        let mut limit = s.max_pause;
        if s.sentence_aware {
            if let Some(pw) = prev {
                limit = if sent_end_re().is_match(pw.text.trim()) {
                    s.sentence_pause
                } else {
                    s.phrase_pause
                };
            }
        }
        prev = Some(w);
        if let Some(last) = groups.last_mut() {
            if !has_cut && (w.start - last.1) <= limit {
                if w.end > last.1 {
                    last.1 = w.end;
                }
                continue;
            }
        }
        groups.push((w.start, w.end));
    }

    let padded: Vec<Interval> = groups
        .into_iter()
        .map(|(a, b)| ((a - s.pad_before).max(0.0), (b + s.pad_after).min(dur)))
        .collect();
    subtract(&merge(&padded, 0.0), &cuts)
}

/// Rescue uncovered non-silent speech regions when sentence-aware mode missed words (only when real speech exists).
pub fn fill_uncovered_speech(an: &mut ClipAnalysis, s: &Settings, min_len: f64) -> usize {
    let live: Vec<Interval> = an
        .words
        .iter()
        .filter(|w| w.status == WordStatus::Keep)
        .map(|w| (w.start - 0.1, w.end + 0.1))
        .collect();
    if live.is_empty() {
        return 0;
    }
    let regions = speech_regions(an, s);
    let added: Vec<Interval> = subtract(&regions, &live)
        .into_iter()
        .filter(|&(a, b)| b - a >= min_len)
        .collect();
    let count = added.len();
    for (a, b) in added {
        an.words.push(Word {
            start: a,
            end: b,
            text: String::new(),
            speaker: None,
            status: WordStatus::Keep,
            audio_rescued: true,
        });
    }
    an.words.sort_by(|a, b| a.start.total_cmp(&b.start));
    count
}
