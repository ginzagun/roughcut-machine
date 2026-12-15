//! Roughcut Machine v2 Core Engine (pure Rust + FFmpeg + DeepFilterNet + Gemini Transcribe 1).

pub mod analyze;
pub mod dedup;
pub mod denoise;
pub mod export;
pub mod ffmpeg;
pub mod gemini;
pub mod intervals;
pub mod pipeline;
pub mod probe;
pub mod rational;
pub mod render;
pub mod report;
pub mod shotlist;
pub mod speech;
pub mod srt;

pub use analyze::{
    CodecPreset, FitMode, OrientationPreset, ResolutionPreset, Settings, TranscribeEngine,
};
pub use ffmpeg::ToolPaths;
pub use pipeline::{run, PipelineError};
pub use probe::SortOrder;
pub use render::query_available_encoders;
pub use report::{fmt_bytes, PipelineReport};
