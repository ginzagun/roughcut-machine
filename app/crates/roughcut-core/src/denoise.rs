//! Optional speech noise suppression via bundled `deep-filter` CLI (DeepFilterNet).

use crate::ffmpeg::{run_cancellable, ToolError, ToolPaths};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DenoiseError {
    #[error("Binary `deep-filter` tidak ditemukan untuk fitur denoise.")]
    NotAvailable,
    #[error("ffmpeg gagal ekstrak audio untuk denoise:\n{0}")]
    Extract(String),
    #[error("deep-filter gagal:\n{0}")]
    DeepFilter(String),
    #[error(transparent)]
    Tool(#[from] ToolError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

pub fn denoise_clip(
    tools: &ToolPaths,
    src: &Path,
    cache_dir: &Path,
    cancel: &AtomicBool,
) -> Result<PathBuf, DenoiseError> {
    let Some(ref df_bin) = tools.deep_filter else {
        return Err(DenoiseError::NotAvailable);
    };
    fs::create_dir_all(cache_dir)?;

    let meta = fs::metadata(src)?;
    let size = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    let mut hasher = Sha256::new();
    hasher.update(src.to_string_lossy().as_bytes());
    hasher.update(size.to_le_bytes());
    hasher.update(mtime.to_le_bytes());
    let key = hex::encode(&hasher.finalize()[..8]);

    let out_cached = cache_dir.join(format!("{key}_df.wav"));
    if out_cached.is_file() {
        return Ok(out_cached);
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let work = cache_dir.join(format!(".df_tmp_{key}_{nanos}"));
    let df_out = work.join("out");
    fs::create_dir_all(&df_out)?;

    let res = (|| -> Result<PathBuf, DenoiseError> {
        let raw_wav = work.join("in.wav");
        let mut ff_cmd = Command::new(&tools.ffmpeg);
        ff_cmd
            .args(["-y", "-v", "error", "-i"])
            .arg(src)
            .args(["-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le"])
            .arg(&raw_wav);
        let ff_out = run_cancellable(ff_cmd, "ffmpeg", cancel)?;
        if !ff_out.status.success() {
            return Err(DenoiseError::Extract(
                String::from_utf8_lossy(&ff_out.stderr).to_string(),
            ));
        }

        let mut df_cmd = Command::new(df_bin);
        df_cmd.arg("-D").arg("-o").arg(&df_out).arg(&raw_wav);
        let df_res = run_cancellable(df_cmd, "deep-filter", cancel)?;
        if !df_res.status.success() {
            return Err(DenoiseError::DeepFilter(
                String::from_utf8_lossy(&df_res.stderr).to_string(),
            ));
        }

        let produced = fs::read_dir(&df_out)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .find(|p| p.extension().and_then(|e| e.to_str()) == Some("wav"))
            .ok_or_else(|| DenoiseError::DeepFilter("Tidak ada file WAV keluaran.".into()))?;

        fs::rename(&produced, &out_cached).or_else(|_| {
            fs::copy(&produced, &out_cached)?;
            Ok::<(), std::io::Error>(())
        })?;
        Ok(out_cached.clone())
    })();

    let _ = fs::remove_dir_all(&work);
    res
}
