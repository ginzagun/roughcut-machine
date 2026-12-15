//! Two-tier duplicate video removal:
//! 1. Exact duplicate: matching file_size + partial SHA-256 + full SHA-256.
//! 2. Visual near-duplicate: matching duration (±0.5s, ratio >= 0.98) + 3-point 9x8 dHash.

use crate::ffmpeg::{run_cancellable, ToolError, ToolPaths};
use crate::probe::Clip;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkippedDuplicate {
    pub path: PathBuf,
    pub duplicate_of: PathBuf,
    pub kind: String, // "exact" | "visual"
    pub bytes: u64,
}

#[derive(Debug, Clone)]
pub struct ExactDedupResult {
    pub kept: Vec<PathBuf>,
    pub skipped: Vec<SkippedDuplicate>,
}

fn partial_sha256(path: &Path, size: u64) -> std::io::Result<[u8; 32]> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let chunk = 65536usize;
    let mut buf = vec![0u8; chunk];

    let offsets: Vec<u64> = if size <= (chunk as u64) * 3 {
        vec![0]
    } else {
        vec![0, size / 2 - (chunk as u64) / 2, size - chunk as u64]
    };

    if offsets.len() == 1 {
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
    } else {
        for off in offsets {
            f.seek(SeekFrom::Start(off))?;
            let n = f.read(&mut buf)?;
            hasher.update(&buf[..n]);
        }
    }
    hasher.update(size.to_le_bytes());
    Ok(hasher.finalize().into())
}

fn full_sha256(path: &Path) -> std::io::Result<[u8; 32]> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 262144];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().into())
}

/// Tier 1 exact duplicate removal before probing. Keeps the first file in input order.
pub fn dedup_exact(paths: &[PathBuf]) -> ExactDedupResult {
    let mut by_size: HashMap<u64, Vec<usize>> = HashMap::new();
    for (idx, p) in paths.iter().enumerate() {
        let size = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        by_size.entry(size).or_default().push(idx);
    }

    let mut dropped: HashMap<usize, SkippedDuplicate> = HashMap::new();
    for (size, indices) in by_size {
        if indices.len() < 2 {
            continue;
        }
        let mut by_partial: HashMap<[u8; 32], Vec<usize>> = HashMap::new();
        for &idx in &indices {
            if let Ok(ph) = partial_sha256(&paths[idx], size) {
                by_partial.entry(ph).or_default().push(idx);
            }
        }
        for (_, p_indices) in by_partial {
            if p_indices.len() < 2 {
                continue;
            }
            let mut seen_full: HashMap<[u8; 32], PathBuf> = HashMap::new();
            for idx in p_indices {
                if let Ok(fh) = full_sha256(&paths[idx]) {
                    if let Some(orig) = seen_full.get(&fh) {
                        dropped.insert(
                            idx,
                            SkippedDuplicate {
                                path: paths[idx].clone(),
                                duplicate_of: orig.clone(),
                                kind: "exact".to_string(),
                                bytes: size,
                            },
                        );
                    } else {
                        seen_full.insert(fh, paths[idx].clone());
                    }
                }
            }
        }
    }

    let mut kept = Vec::with_capacity(paths.len() - dropped.len());
    let mut skipped = Vec::with_capacity(dropped.len());
    for (idx, p) in paths.iter().enumerate() {
        if let Some(d) = dropped.remove(&idx) {
            skipped.push(d);
        } else {
            kept.push(p.clone());
        }
    }
    ExactDedupResult { kept, skipped }
}

/// Compute 64-bit dHash from 9x8 grayscale pixels.
fn dhash_9x8(gray: &[u8]) -> u64 {
    if gray.len() < 72 {
        return 0;
    }
    let mut h = 0u64;
    let mut bit = 0u32;
    for y in 0..8 {
        let row = y * 9;
        for x in 0..8 {
            if gray[row + x] > gray[row + x + 1] {
                h |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    h
}

fn clip_3pt_dhash(tools: &ToolPaths, clip: &Clip, cancel: &AtomicBool) -> Result<Option<[u64; 3]>, ToolError> {
    if !clip.has_video || clip.duration <= 0.2 {
        return Ok(None);
    }
    let mut hashes = [0u64; 3];
    for (i, frac) in [0.20, 0.50, 0.80].iter().enumerate() {
        let t = (clip.duration * frac).max(0.0).min((clip.duration - 0.05).max(0.0));
        let mut cmd = Command::new(&tools.ffmpeg);
        cmd.args([
            "-v",
            "error",
            "-ss",
            &format!("{t:.3}"),
            "-i",
        ])
        .arg(&clip.path)
        .args([
            "-an",
            "-sn",
            "-frames:v",
            "1",
            "-vf",
            "scale=9:8,format=gray",
            "-f",
            "rawvideo",
            "-",
        ]);
        let out = run_cancellable(cmd, "ffmpeg", cancel)?;
        if !out.status.success() || out.stdout.len() < 72 {
            return Ok(None);
        }
        hashes[i] = dhash_9x8(&out.stdout[..72]);
    }
    Ok(Some(hashes))
}

fn hashes_match(a: &[u64; 3], b: &[u64; 3]) -> bool {
    (0..3).all(|i| (a[i] ^ b[i]).count_ones() <= 6)
}

/// Quality score tuple for deciding which near-duplicate copy to keep:
/// (pixel_count, file_size, negative original index so earlier wins ties).
fn quality_rank(clip: &Clip, idx: usize) -> (i64, u64, isize) {
    let pixels = (clip.width as i64) * (clip.height as i64);
    (pixels, clip.file_size, -(idx as isize))
}

/// Tier 2 visual near-duplicate removal among probed clips.
pub fn dedup_visual(
    tools: &ToolPaths,
    clips: Vec<Clip>,
    cancel: &AtomicBool,
) -> Result<(Vec<Clip>, Vec<SkippedDuplicate>), ToolError> {
    let n = clips.len();
    if n < 2 {
        return Ok((clips, Vec::new()));
    }

    // Find clips that share a similar duration with at least one other clip.
    let mut needs_hash = vec![false; n];
    for i in 0..n {
        if !clips[i].has_video || clips[i].duration <= 0.2 {
            continue;
        }
        for j in (i + 1)..n {
            if !clips[j].has_video || clips[j].duration <= 0.2 {
                continue;
            }
            let d1 = clips[i].duration;
            let d2 = clips[j].duration;
            let max_d = d1.max(d2);
            let min_d = d1.min(d2);
            if (d1 - d2).abs() <= 0.5 && (min_d / max_d) >= 0.98 {
                needs_hash[i] = true;
                needs_hash[j] = true;
            }
        }
    }

    let mut hashes: Vec<Option<[u64; 3]>> = vec![None; n];
    for i in 0..n {
        if needs_hash[i] {
            hashes[i] = clip_3pt_dhash(tools, &clips[i], cancel)?;
        }
    }

    let mut dropped_of: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        if dropped_of[i].is_some() {
            continue;
        }
        let Some(hi) = hashes[i] else { continue };
        for j in (i + 1)..n {
            if dropped_of[j].is_some() {
                continue;
            }
            let Some(hj) = hashes[j] else { continue };
            let d1 = clips[i].duration;
            let d2 = clips[j].duration;
            let max_d = d1.max(d2);
            let min_d = d1.min(d2);
            if (d1 - d2).abs() <= 0.5 && (min_d / max_d) >= 0.98 && hashes_match(&hi, &hj) {
                if quality_rank(&clips[i], i) >= quality_rank(&clips[j], j) {
                    dropped_of[j] = Some(i);
                } else {
                    dropped_of[i] = Some(j);
                    break;
                }
            }
        }
    }

    // Resolve transitive parent if an intermediate winner was itself later dropped.
    let mut resolved_parent = vec![None; n];
    for i in 0..n {
        if let Some(mut p) = dropped_of[i] {
            let mut steps = 0;
            while let Some(pp) = dropped_of[p] {
                p = pp;
                steps += 1;
                if steps > n {
                    break;
                }
            }
            resolved_parent[i] = Some(p);
        }
    }

    let mut kept = Vec::with_capacity(n);
    let mut skipped = Vec::new();
    for (idx, clip) in clips.into_iter().enumerate() {
        if let Some(parent_idx) = resolved_parent[idx] {
            // Note: parent_idx is guaranteed kept. We can read its path from kept? Not yet built;
            // clone from a quick lookup? Wait — we consumed `clips`, so let's capture paths first.
            skipped.push((idx, parent_idx, clip));
        } else {
            kept.push((idx, clip));
        }
    }

    let kept_paths: HashMap<usize, PathBuf> = kept
        .iter()
        .map(|(idx, c)| (*idx, c.path.clone()))
        .collect();
    let skipped_out = skipped
        .into_iter()
        .map(|(idx, parent_idx, clip)| {
            let orig = kept_paths
                .get(&parent_idx)
                .cloned()
                .unwrap_or_else(|| clip.path.clone());
            let _ = idx;
            SkippedDuplicate {
                bytes: clip.file_size,
                path: clip.path,
                duplicate_of: orig,
                kind: "visual".to_string(),
            }
        })
        .collect();
    let kept_clips = kept.into_iter().map(|(_, c)| c).collect();
    Ok((kept_clips, skipped_out))
}
