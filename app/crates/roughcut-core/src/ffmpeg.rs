//! FFmpeg / FFprobe tool resolution and cancellable process execution.

use std::env;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ToolError {
    #[error("FFmpeg atau FFprobe tidak ditemukan. Pastikan aplikasi terpasang lengkap atau install ffmpeg.")]
    NotFound,
    #[error("Proses dibatalkan oleh pengguna.")]
    Cancelled,
    #[error("Gagal menjalankan {tool}: {source}")]
    Io {
        tool: String,
        #[source]
        source: std::io::Error,
    },
}

#[derive(Debug, Clone)]
pub struct ToolPaths {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
    pub deep_filter: Option<PathBuf>,
    pub bundled: bool,
}

fn is_executable_file(p: &Path) -> bool {
    if !p.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = p.metadata() {
            return (meta.permissions().mode() & 0o111) != 0;
        }
    }
    true
}

fn target_triple() -> &'static str {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    { "aarch64-apple-darwin" }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    { "x86_64-apple-darwin" }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    { "x86_64-unknown-linux-gnu" }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    { "aarch64-unknown-linux-gnu" }
    #[cfg(not(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
    )))]
    { "unknown" }
}

fn find_one(name: &str, env_key: &str) -> Option<(PathBuf, bool)> {
    if let Ok(val) = env::var(env_key) {
        let p = PathBuf::from(val);
        if is_executable_file(&p) {
            return Some((p, false));
        }
    }

    let triple = target_triple();
    let suffixed = format!("{name}-{triple}");

    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            // Tauri bundles externalBin sidecars right next to the executable without triple suffix
            // (or in ../Resources/binaries, or with triple suffix during dev/cargo run).
            let bundled_candidates = [
                dir.join(name),
                dir.join(&suffixed),
                dir.join("binaries").join(name),
                dir.join("binaries").join(&suffixed),
                dir.join("../Resources/binaries").join(name),
                dir.join("../Resources/binaries").join(&suffixed),
                dir.join("../Resources").join(name),
            ];
            for c in bundled_candidates {
                if is_executable_file(&c) {
                    return Some((c, true));
                }
            }
            // Cargo workspace dev layout: target/debug/roughcut -> ../../src-tauri/binaries/
            for ancestor in dir.ancestors().take(4) {
                let c1 = ancestor.join("src-tauri/binaries").join(&suffixed);
                if is_executable_file(&c1) {
                    return Some((c1, true));
                }
                let c2 = ancestor.join("src-tauri/binaries").join(name);
                if is_executable_file(&c2) {
                    return Some((c2, true));
                }
            }
        }
    }

    if let Ok(path_var) = env::var("PATH") {
        for entry in env::split_paths(&path_var) {
            let p = entry.join(name);
            if is_executable_file(&p) {
                return Some((p, false));
            }
        }
    }

    for fallback in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"] {
        let p = Path::new(fallback).join(name);
        if is_executable_file(&p) {
            return Some((p, false));
        }
    }
    if let Ok(home) = env::var("HOME") {
        let p = Path::new(&home).join(".local/bin").join(name);
        if is_executable_file(&p) {
            return Some((p, false));
        }
    }

    None
}

impl ToolPaths {
    pub fn resolve() -> Result<Self, ToolError> {
        let (ffmpeg, b1) = find_one("ffmpeg", "ROUGHCUT_FFMPEG").ok_or(ToolError::NotFound)?;
        let (ffprobe, b2) = find_one("ffprobe", "ROUGHCUT_FFPROBE").ok_or(ToolError::NotFound)?;
        let deep_filter = find_one("deep-filter", "ROUGHCUT_DEEP_FILTER").map(|(p, _)| p);
        Ok(Self {
            ffmpeg,
            ffprobe,
            deep_filter,
            bundled: b1 && b2,
        })
    }
}

/// Run a command with piped stdout/stderr, polling `cancel` every 50 ms and killing child on cancel.
pub fn run_cancellable(mut cmd: Command, tool_name: &str, cancel: &AtomicBool) -> Result<Output, ToolError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(ToolError::Cancelled);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| ToolError::Io {
        tool: tool_name.to_string(),
        source: e,
    })?;

    let mut out_pipe = child.stdout.take();
    let mut err_pipe = child.stderr.take();

    // Drain stdout/stderr concurrently on small reader threads so pipe buffers never deadlock.
    let out_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = out_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = err_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });

    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = out_handle.join();
            let _ = err_handle.join();
            return Err(ToolError::Cancelled);
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => thread::sleep(Duration::from_millis(40)),
            Err(e) => {
                let _ = child.kill();
                let _ = out_handle.join();
                let _ = err_handle.join();
                return Err(ToolError::Io {
                    tool: tool_name.to_string(),
                    source: e,
                });
            }
        }
    };

    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}
