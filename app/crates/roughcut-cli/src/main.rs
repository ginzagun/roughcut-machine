use clap::{Parser, ValueEnum};
use roughcut_core::{
    fmt_bytes, run, CodecPreset, FitMode, OrientationPreset, ResolutionPreset, Settings,
    SortOrder, TranscribeEngine,
};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliEngine {
    Silence,
    Stockshot,
    Gemini,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliCodec {
    Hevc,
    H264,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliOrientation {
    Source,
    Horizontal,
    Vertical,
    Square,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliResolution {
    Source,
    #[value(name = "4k")]
    P2160,
    #[value(name = "1080p")]
    P1080,
    #[value(name = "720p")]
    P720,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliFit {
    Pad,
    Crop,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSort {
    Time,
    Name,
    None,
}

#[derive(Debug, Parser)]
#[command(
    name = "roughcut",
    version,
    about = "Roughcut Machine v2: offline + Gemini Transcribe 1, hasilkan MP4 hemat tajam + SRT + Shotlist headless"
)]
struct Args {
    /// File video atau folder input
    #[arg(required = true)]
    inputs: Vec<PathBuf>,

    /// Folder output (default: <folder input>/roughcut)
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Nama hasil output
    #[arg(short, long)]
    name: Option<String>,

    /// Mode potong (stockshot = visual offline, silence = jeda audio, gemini = transkrip online)
    #[arg(long, value_enum, default_value_t = CliEngine::Silence)]
    engine: CliEngine,

    /// Bahasa bicara (id, ar, en, id,ar, auto)
    #[arg(long, default_value = "id")]
    lang: String,

    /// Gemini API key (opsional, default pakai GEMINI_API_KEY env atau ~/.env)
    #[arg(long)]
    gemini_api_key: Option<String>,

    /// Matikan deteksi pembicara (speaker diarization)
    #[arg(long)]
    no_diarize: bool,

    /// Potong hanya antar kalimat / jeda panjang
    #[arg(long)]
    sentence_aware: bool,

    /// Jangan buang filler ("eee/emm/anu")
    #[arg(long)]
    keep_fillers: bool,

    /// Jangan buang retake (take awal)
    #[arg(long)]
    keep_retakes: bool,

    /// Hapus kata berulang ("saya saya" -> "saya")
    #[arg(long)]
    remove_stutter: bool,

    /// Bersihkan noise audio dengan DeepFilterNet (deep-filter)
    #[arg(long)]
    denoise: bool,

    /// Codec video output
    #[arg(long, value_enum, default_value_t = CliCodec::Hevc)]
    codec: CliCodec,

    /// Orientasi video output
    #[arg(long, value_enum, default_value_t = CliOrientation::Source)]
    orientation: CliOrientation,

    /// Ukuran / resolusi output
    #[arg(long, value_enum, default_value_t = CliResolution::Source)]
    resolution: CliResolution,

    /// Cara menyesuaikan rasio aspek (pad = bar hitam, crop = penuhi layar)
    #[arg(long, value_enum, default_value_t = CliFit::Pad)]
    fit: CliFit,

    /// Urutan klip
    #[arg(long, value_enum, default_value_t = CliSort::Time)]
    sort: CliSort,

    /// Jeda audio maksimal sebelum dipotong (detik)
    #[arg(long, default_value_t = 0.60)]
    max_pause: f64,

    /// Threshold keheningan (dB)
    #[arg(long, default_value_t = -35.0)]
    silence_db: f64,

    /// Jangan buang file duplikat
    #[arg(long)]
    no_dedup: bool,

    /// Jangan cek duplikat visual (hanya exact hash)
    #[arg(long)]
    no_visual_dedup: bool,

    /// Jangan buang frame blur
    #[arg(long)]
    keep_blur: bool,

    /// Jangan buang b-roll goyang/terayun
    #[arg(long)]
    keep_shaky: bool,

    /// Jangan buang shot unpurpose (langit/tembok polos, tertutup jari, silau, gelap)
    #[arg(long)]
    keep_unpurpose: bool,

    /// Jangan buang layar blank/hitam
    #[arg(long)]
    keep_black: bool,

    /// Normalisasi audio -14 LUFS
    #[arg(long)]
    loudnorm: bool,

    /// Export timeline DaVinci Resolve (.fcpxml)
    #[arg(long)]
    fcpxml: bool,

    /// Jangan buat file subtitle SRT
    #[arg(long)]
    no_srt: bool,

    /// Jangan buat file shotlist (.json / .md)
    #[arg(long)]
    no_shotlist: bool,

    /// Hanya tulis FCPXML/SRT/Shotlist/laporan tanpa render MP4
    #[arg(long)]
    no_render: bool,

    /// Cetak laporan JSON ke stdout
    #[arg(long)]
    json: bool,
}

fn main() -> ExitCode {
    let args = Args::parse();

    let mut settings = Settings::default();
    settings.engine = match args.engine {
        CliEngine::Stockshot => TranscribeEngine::Stockshot,
        CliEngine::Silence => TranscribeEngine::Silence,
        CliEngine::Gemini => TranscribeEngine::Gemini,
    };
    settings.lang = args.lang;
    settings.gemini_api_key = args.gemini_api_key;
    settings.diarize = !args.no_diarize;
    settings.sentence_aware = args.sentence_aware;
    settings.remove_fillers = !args.keep_fillers;
    settings.remove_retakes = !args.keep_retakes;
    settings.remove_stutter = args.remove_stutter;
    settings.denoise = args.denoise;
    settings.codec = match args.codec {
        CliCodec::Hevc => CodecPreset::Hevc,
        CliCodec::H264 => CodecPreset::H264,
    };
    settings.orientation = match args.orientation {
        CliOrientation::Source => OrientationPreset::Source,
        CliOrientation::Horizontal => OrientationPreset::Horizontal,
        CliOrientation::Vertical => OrientationPreset::Vertical,
        CliOrientation::Square => OrientationPreset::Square,
    };
    settings.resolution = match args.resolution {
        CliResolution::Source => ResolutionPreset::Source,
        CliResolution::P2160 => ResolutionPreset::P2160,
        CliResolution::P1080 => ResolutionPreset::P1080,
        CliResolution::P720 => ResolutionPreset::P720,
    };
    settings.fit = match args.fit {
        CliFit::Pad => FitMode::Pad,
        CliFit::Crop => FitMode::Crop,
    };
    settings.sort = match args.sort {
        CliSort::Time => SortOrder::Time,
        CliSort::Name => SortOrder::Name,
        CliSort::None => SortOrder::None,
    };
    settings.max_pause = args.max_pause;
    settings.silence_db = args.silence_db;
    settings.dedup = !args.no_dedup;
    settings.dedup_visual = !args.no_visual_dedup;
    settings.remove_blur = !args.keep_blur;
    settings.remove_shaky = !args.keep_shaky;
    settings.remove_unpurpose = !args.keep_unpurpose;
    settings.remove_black = !args.keep_black;
    settings.loudnorm = args.loudnorm;
    settings.write_fcpxml = args.fcpxml || args.no_render;
    settings.write_srt = !args.no_srt;
    settings.write_shotlist = !args.no_shotlist;
    settings.render_video = !args.no_render;

    let cancel = AtomicBool::new(false);
    let json_mode = args.json;

    let res = run(
        &args.inputs,
        args.output.as_deref(),
        args.name.as_deref(),
        &settings,
        &cancel,
        &|msg| {
            if !json_mode {
                eprintln!("[roughcut] {msg}");
            }
        },
        &|_frac, _stage| {},
    );

    match res {
        Ok(report) => {
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
                );
            } else {
                println!(
                    "Durasi : {:.1}s -> {:.1}s (hemat {:.1}%)",
                    report.duration_in, report.duration_out, report.duration_saved_pct
                );
                if report.bytes_out > 0 {
                    println!(
                        "Storage: {} -> {} (hemat {:.1}%)",
                        fmt_bytes(report.bytes_in),
                        fmt_bytes(report.bytes_out),
                        report.bytes_saved_pct
                    );
                }
                println!("Duplikat dibuang: {} file", report.duplicates_removed);
                for (k, v) in &report.outputs {
                    println!("  {k}: {}", v.display());
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}
