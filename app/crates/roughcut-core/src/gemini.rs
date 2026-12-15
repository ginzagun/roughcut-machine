//! Online transcription via Google `gemini-transcribe-1` (v1beta Files + Interactions API).

use crate::ffmpeg::{run_cancellable, ToolError, ToolPaths};
use crate::speech::{Word, WordStatus};
use reqwest::blocking::Client;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;

pub const GEMINI_MODEL: &str = "gemini-transcribe-1";

#[derive(Debug, Error)]
pub enum GeminiError {
    #[error("GEMINI_API_KEY tidak ditemukan. Set env `GEMINI_API_KEY`, simpan di `~/.env`, atau isi kolom Gemini API Key di aplikasi.")]
    MissingApiKey,
    #[error("ffmpeg gagal ekstrak audio MP3 untuk Gemini:\n{0}")]
    ExtractAudio(String),
    #[error("Gemini API error ({status}): {body}")]
    Api { status: u16, body: String },
    #[error("Gagal menghubungi Gemini API: {0}")]
    Network(#[from] reqwest::Error),
    #[error(transparent)]
    Tool(#[from] ToolError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

pub fn resolve_gemini_api_key(explicit: Option<&str>) -> Option<String> {
    if let Some(k) = explicit {
        let t = k.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    for key in ["GEMINI_API_KEY", "GOOGLE_API_KEY"] {
        if let Ok(v) = env::var(key) {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    if let Ok(home) = env::var("HOME") {
        for fname in [".env", ".roughcut_env"] {
            let p = Path::new(&home).join(fname);
            if let Ok(txt) = fs::read_to_string(&p) {
                for line in txt.lines() {
                    let s = line.trim();
                    if s.is_empty() || s.starts_with('#') {
                        continue;
                    }
                    if let Some((k, v)) = s.split_once('=') {
                        let k = k.trim().strip_prefix("export ").unwrap_or(k.trim()).trim();
                        if k == "GEMINI_API_KEY" || k == "GOOGLE_API_KEY" {
                            let val = v.trim().trim_matches('"').trim_matches('\'');
                            if !val.is_empty() {
                                return Some(val.to_string());
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

pub fn map_language_codes(lang: Option<&str>) -> Option<Vec<String>> {
    let raw = lang?.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("auto") {
        return None;
    }
    let map: HashMap<&str, &str> = [
        ("id", "id-ID"),
        ("ar", "ar-SA"),
        ("en", "en-US"),
        ("ms", "ms-MY"),
        ("jv", "jv-ID"),
        ("su", "su-ID"),
        ("ja", "ja-JP"),
        ("ko", "ko-KR"),
        ("zh", "zh-CN"),
        ("fr", "fr-FR"),
        ("de", "de-DE"),
        ("es", "es-ES"),
        ("tr", "tr-TR"),
    ]
    .into_iter()
    .collect();

    let mut out = Vec::new();
    for part in raw.split(',') {
        let code = part.trim();
        if code.is_empty() || code.eq_ignore_ascii_case("auto") {
            continue;
        }
        if code.contains('-') || code.contains('_') {
            out.push(code.replace('_', "-"));
        } else if let Some(&mapped) = map.get(code.to_ascii_lowercase().as_str()) {
            out.push(mapped.to_string());
        } else {
            out.push(code.to_string());
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

fn parse_offset(val: Option<&Value>) -> f64 {
    let Some(v) = val else { return 0.0 };
    if let Some(n) = v.as_f64() {
        return n;
    }
    if let Some(s) = v.as_str() {
        let cleaned = s.trim().trim_end_matches(|c| c == 's' || c == 'S');
        return cleaned.parse::<f64>().unwrap_or(0.0);
    }
    0.0
}

fn push_word_info(arr: &[Value], out: &mut Vec<Word>) {
    for ann in arr {
        if let Some(t) = ann.get("type").and_then(|v| v.as_str()) {
            if t != "word_info" {
                continue;
            }
        }
        let text = ann
            .get("text")
            .or_else(|| ann.get("word"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let st = parse_offset(ann.get("start_offset"));
        let en = parse_offset(ann.get("end_offset"));
        if text.is_empty() || en <= st {
            continue;
        }
        let speaker = ann
            .get("speaker")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        out.push(Word {
            start: st,
            end: en,
            text,
            speaker,
            status: WordStatus::Keep,
            audio_rescued: false,
        });
    }
}

pub fn parse_gemini_interaction(val: &Value) -> Vec<Word> {
    let mut words = Vec::new();
    if let Some(outputs) = val.get("outputs").and_then(|v| v.as_array()) {
        for out in outputs {
            if let Some(ot) = out.get("type").and_then(|v| v.as_str()) {
                if ot != "text" {
                    continue;
                }
            }
            if let Some(anns) = out.get("annotations").and_then(|v| v.as_array()) {
                push_word_info(anns, &mut words);
            }
        }
    }
    if words.is_empty() {
        if let Some(anns) = val
            .get("transcription_metadata")
            .and_then(|m| m.get("word_info"))
            .and_then(|v| v.as_array())
        {
            push_word_info(anns, &mut words);
        }
    }
    words
}

fn upload_audio_file(client: &Client, api_key: &str, mp3_path: &Path) -> Result<(String, String, Option<String>), GeminiError> {
    let bytes = fs::read(mp3_path)?;
    let num_bytes = bytes.len();

    let start_resp = client
        .post("https://generativelanguage.googleapis.com/upload/v1beta/files")
        .header("x-goog-api-key", api_key)
        .header("X-Goog-Upload-Protocol", "resumable")
        .header("X-Goog-Upload-Command", "start")
        .header("X-Goog-Upload-Header-Content-Length", num_bytes.to_string())
        .header("X-Goog-Upload-Header-Content-Type", "audio/mpeg")
        .json(&json!({
            "file": {
                "display_name": mp3_path.file_name().and_then(|n| n.to_str()).unwrap_or("audio.mp3")
            }
        }))
        .send()?;

    if !start_resp.status().is_success() {
        let st = start_resp.status().as_u16();
        let body = start_resp.text().unwrap_or_default();
        return Err(GeminiError::Api { status: st, body });
    }

    let upload_url = start_resp
        .headers()
        .get("x-goog-upload-url")
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| GeminiError::Api {
            status: 500,
            body: "Missing x-goog-upload-url header from Gemini Files API".into(),
        })?
        .to_string();

    let up_resp = client
        .post(&upload_url)
        .header("Content-Length", num_bytes.to_string())
        .header("X-Goog-Upload-Offset", "0")
        .header("X-Goog-Upload-Command", "upload, finalize")
        .body(bytes)
        .send()?;

    if !up_resp.status().is_success() {
        let st = up_resp.status().as_u16();
        let body = up_resp.text().unwrap_or_default();
        return Err(GeminiError::Api { status: st, body });
    }

    let info: Value = up_resp.json()?;
    let file_obj = info.get("file").unwrap_or(&info);
    let uri = file_obj
        .get("uri")
        .and_then(|v| v.as_str())
        .ok_or_else(|| GeminiError::Api {
            status: 500,
            body: "Missing file.uri in Gemini upload response".into(),
        })?
        .to_string();
    let mime = file_obj
        .get("mimeType")
        .or_else(|| file_obj.get("mime_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("audio/mpeg")
        .to_string();
    let name = file_obj
        .get("name")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    Ok((uri, mime, name))
}

fn delete_remote_file(client: &Client, api_key: &str, name: &str) {
    let clean = name.trim_start_matches('/');
    let url = format!("https://generativelanguage.googleapis.com/v1beta/{clean}");
    let _ = client.delete(url).header("x-goog-api-key", api_key).send();
}

pub fn transcribe_gemini(
    tools: &ToolPaths,
    audio_src: &Path,
    duration: f64,
    lang: Option<&str>,
    api_key: Option<&str>,
    diarize: bool,
    cache_dir: &Path,
    cancel: &AtomicBool,
    on_progress: &dyn Fn(f64),
) -> Result<Vec<Word>, GeminiError> {
    fs::create_dir_all(cache_dir)?;

    let meta = fs::metadata(audio_src)?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut hasher = Sha256::new();
    hasher.update(audio_src.to_string_lossy().as_bytes());
    hasher.update(meta.len().to_le_bytes());
    hasher.update(mtime.to_le_bytes());
    hasher.update(GEMINI_MODEL.as_bytes());
    hasher.update(lang.unwrap_or("").as_bytes());
    hasher.update([if diarize { 1 } else { 0 }]);
    let cache_file = cache_dir.join(format!("{}_gemini.json", hex::encode(&hasher.finalize()[..8])));

    if cache_file.is_file() {
        if let Ok(txt) = fs::read_to_string(&cache_file) {
            if let Ok(words) = serde_json::from_str::<Vec<Word>>(&txt) {
                on_progress(1.0);
                return Ok(words);
            }
        }
    }

    let key = resolve_gemini_api_key(api_key).ok_or(GeminiError::MissingApiKey)?;
    if cancel.load(Ordering::Relaxed) {
        return Err(ToolError::Cancelled.into());
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp_dir = cache_dir.join(format!(".gem_tmp_{nanos}"));
    fs::create_dir_all(&tmp_dir)?;

    let res = (|| -> Result<Vec<Word>, GeminiError> {
        let mp3 = tmp_dir.join("audio.mp3");
        let mut ff = Command::new(&tools.ffmpeg);
        ff.args(["-y", "-v", "error", "-i"])
            .arg(audio_src)
            .args(["-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", "-c:a", "libmp3lame"])
            .arg(&mp3);
        let out = run_cancellable(ff, "ffmpeg", cancel)?;
        if !out.status.success() {
            return Err(GeminiError::ExtractAudio(
                String::from_utf8_lossy(&out.stderr).to_string(),
            ));
        }

        if cancel.load(Ordering::Relaxed) {
            return Err(ToolError::Cancelled.into());
        }
        on_progress(0.25);

        let client = Client::builder()
            .timeout(Duration::from_secs(600))
            .build()?;

        let (uri, mime, remote_name) = upload_audio_file(&client, &key, &mp3)?;
        on_progress(0.55);

        let result = (|| -> Result<Vec<Word>, GeminiError> {
            let codes = map_language_codes(lang);
            let use_diarize = diarize && duration <= 880.0;

            let call_interaction = |with_diarize: bool| -> Result<Value, GeminiError> {
                let mut tc = serde_json::Map::new();
                tc.insert("timestamp_granularities".into(), json!(["word"]));
                if let Some(ref c) = codes {
                    tc.insert("language_codes".into(), json!(c));
                }
                if with_diarize {
                    tc.insert("diarization_mode".into(), json!("speaker"));
                }
                let body = json!({
                    "model": GEMINI_MODEL,
                    "input": [{
                        "type": "audio",
                        "uri": uri,
                        "mime_type": mime,
                    }],
                    "generation_config": {
                        "transcription_config": Value::Object(tc)
                    }
                });
                let resp = client
                    .post("https://generativelanguage.googleapis.com/v1beta/interactions")
                    .header("x-goog-api-key", &key)
                    .json(&body)
                    .send()?;
                if !resp.status().is_success() {
                    let st = resp.status().as_u16();
                    let text = resp.text().unwrap_or_default();
                    return Err(GeminiError::Api { status: st, body: text });
                }
                Ok(resp.json()?)
            };

            let val = match call_interaction(use_diarize) {
                Ok(v) => v,
                Err(GeminiError::Api { status, .. }) if use_diarize && status == 400 => {
                    call_interaction(false)?
                }
                Err(e) => return Err(e),
            };
            on_progress(0.95);
            Ok(parse_gemini_interaction(&val))
        })();

        if let Some(ref rname) = remote_name {
            delete_remote_file(&client, &key, rname);
        }

        let words = result?;
        let _ = fs::write(
            &cache_file,
            serde_json::to_string(&words).unwrap_or_else(|_| "[]".into()),
        );
        on_progress(1.0);
        Ok(words)
    })();

    let _ = fs::remove_dir_all(&tmp_dir);
    res
}
