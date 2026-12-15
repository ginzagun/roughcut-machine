#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use roughcut_core::{
    query_available_encoders, run, PipelineReport, Settings, ToolPaths,
};
use serde::Serialize;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tauri::{AppHandle, Emitter, State};

struct AppState {
    cancel: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
}

#[derive(Serialize)]
struct EnvStatus {
    ffmpeg_path: String,
    ffprobe_path: String,
    bundled: bool,
    has_deep_filter: bool,
    os: &'static str,
    arch: &'static str,
    has_hevc_hw: bool,
    has_h264_hw: bool,
    has_libx265: bool,
}

#[derive(Clone, Serialize)]
struct ProgressPayload {
    fraction: f64,
    stage: String,
}

#[derive(Clone, Serialize)]
struct DonePayload {
    ok: bool,
    report: Option<PipelineReport>,
    error: Option<String>,
    cancelled: bool,
}

#[tauri::command]
fn check_environment() -> Result<EnvStatus, String> {
    let tools = ToolPaths::resolve().map_err(|e| e.to_string())?;
    let cancel = AtomicBool::new(false);
    let encs = query_available_encoders(&tools, &cancel).unwrap_or_default();
    let is_mac = cfg!(target_os = "macos");
    Ok(EnvStatus {
        ffmpeg_path: tools.ffmpeg.display().to_string(),
        ffprobe_path: tools.ffprobe.display().to_string(),
        bundled: tools.bundled,
        has_deep_filter: tools.deep_filter.is_some(),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        has_hevc_hw: is_mac && encs.contains("hevc_videotoolbox"),
        has_h264_hw: is_mac && encs.contains("h264_videotoolbox"),
        has_libx265: encs.contains("libx265"),
    })
}

#[tauri::command]
fn start_roughcut(
    app: AppHandle,
    state: State<'_, AppState>,
    inputs: Vec<String>,
    settings: Settings,
) -> Result<(), String> {
    if inputs.is_empty() {
        return Err("Pilih folder atau file video terlebih dahulu.".to_string());
    }
    if state
        .running
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("Proses roughcut sedang berjalan.".to_string());
    }

    state.cancel.store(false, Ordering::SeqCst);
    let cancel = Arc::clone(&state.cancel);
    let running = Arc::clone(&state.running);
    let input_paths: Vec<PathBuf> = inputs.into_iter().map(PathBuf::from).collect();

    std::thread::spawn(move || {
        let res = run(
            &input_paths,
            None,
            None,
            &settings,
            &cancel,
            &|msg| {
                let _ = app.emit("roughcut-log", msg.to_string());
            },
            &|fraction, stage| {
                let _ = app.emit(
                    "roughcut-progress",
                    ProgressPayload {
                        fraction,
                        stage: stage.to_string(),
                    },
                );
            },
        );

        let cancelled = cancel.load(Ordering::SeqCst);
        running.store(false, Ordering::SeqCst);

        let payload = match res {
            Ok(report) => DonePayload {
                ok: true,
                report: Some(report),
                error: None,
                cancelled: false,
            },
            Err(e) => DonePayload {
                ok: false,
                report: None,
                error: Some(e.to_string()),
                cancelled,
            },
        };
        let _ = app.emit("roughcut-done", payload);
    });

    Ok(())
}

#[tauri::command]
fn cancel_roughcut(state: State<'_, AppState>) -> Result<(), String> {
    state.cancel.store(true, Ordering::SeqCst);
    Ok(())
}

#[tauri::command]
fn reveal_path(path: String) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = Command::new("open");
        c.arg(&path);
        c
    };
    #[cfg(target_os = "linux")]
    let mut cmd = {
        let mut c = Command::new("xdg-open");
        c.arg(&path);
        c
    };
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let mut cmd = {
        let mut c = Command::new("explorer");
        c.arg(&path);
        c
    };

    cmd.spawn()
        .map(|_| ())
        .map_err(|e| format!("Gagal membuka folder: {e}"))
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState {
            cancel: Arc::new(AtomicBool::new(false)),
            running: Arc::new(AtomicBool::new(false)),
        })
        .invoke_handler(tauri::generate_handler![
            check_environment,
            start_roughcut,
            cancel_roughcut,
            reveal_path
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
