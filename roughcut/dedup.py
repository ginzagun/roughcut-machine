"""Two-tier duplicate video removal: exact SHA-256 + 3-point perceptual dHash."""
from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .probe import Clip


@dataclass
class SkippedDuplicate:
    path: Path
    duplicate_of: Path
    kind: str  # "exact" | "visual"
    bytes: int


def _partial_sha256(path: Path, size: int) -> str:
    h = hashlib.sha256()
    chunk = 65536
    with path.open("rb") as f:
        if size <= chunk * 3:
            while buf := f.read(chunk):
                h.update(buf)
        else:
            for off in (0, size // 2 - chunk // 2, size - chunk):
                f.seek(off)
                h.update(f.read(chunk))
    h.update(size.to_bytes(8, "little"))
    return h.hexdigest()


def _full_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while buf := f.read(262144):
            h.update(buf)
    return h.hexdigest()


def dedup_exact(paths: list[Path]) -> tuple[list[Path], list[SkippedDuplicate]]:
    """Tier 1 exact duplicate removal before probing; keeps first file in input order."""
    by_size: dict[int, list[int]] = {}
    sizes: dict[int, int] = {}
    for idx, p in enumerate(paths):
        sz = p.stat().st_size if p.exists() else 0
        sizes[idx] = sz
        by_size.setdefault(sz, []).append(idx)

    dropped: dict[int, SkippedDuplicate] = {}
    for sz, indices in by_size.items():
        if len(indices) < 2:
            continue
        by_partial: dict[str, list[int]] = {}
        for idx in indices:
            try:
                by_partial.setdefault(_partial_sha256(paths[idx], sz), []).append(idx)
            except OSError:
                continue
        for p_indices in by_partial.values():
            if len(p_indices) < 2:
                continue
            seen_full: dict[str, Path] = {}
            for idx in p_indices:
                try:
                    fh = _full_sha256(paths[idx])
                except OSError:
                    continue
                if fh in seen_full:
                    dropped[idx] = SkippedDuplicate(
                        path=paths[idx], duplicate_of=seen_full[fh], kind="exact", bytes=sz,
                    )
                else:
                    seen_full[fh] = paths[idx]

    kept = [p for idx, p in enumerate(paths) if idx not in dropped]
    skipped = [dropped[idx] for idx in sorted(dropped)]
    return kept, skipped


def _dhash_9x8(gray: bytes) -> int:
    if len(gray) < 72:
        return 0
    h = 0
    bit = 0
    for y in range(8):
        row = y * 9
        for x in range(8):
            if gray[row + x] > gray[row + x + 1]:
                h |= 1 << bit
            bit += 1
    return h


def _clip_3pt_dhash(clip: Clip) -> tuple[int, int, int] | None:
    if not clip.has_video or clip.duration <= 0.2:
        return None
    hashes: list[int] = []
    for frac in (0.20, 0.50, 0.80):
        t = max(0.0, min(max(0.0, clip.duration - 0.05), clip.duration * frac))
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(clip.path),
             "-an", "-sn", "-frames:v", "1", "-vf", "scale=9:8,format=gray",
             "-f", "rawvideo", "-"],
            capture_output=True,
        )
        if r.returncode != 0 or len(r.stdout) < 72:
            return None
        hashes.append(_dhash_9x8(r.stdout[:72]))
    return (hashes[0], hashes[1], hashes[2])


def _hashes_match(a: tuple[int, int, int], b: tuple[int, int, int]) -> bool:
    return all((x ^ y).bit_count() <= 6 for x, y in zip(a, b))


def _quality_rank(clip: Clip, idx: int) -> tuple[int, int, int]:
    return (clip.width * clip.height, clip.file_size, -idx)


def dedup_visual(clips: list[Clip]) -> tuple[list[Clip], list[SkippedDuplicate]]:
    """Tier 2 visual near-duplicate removal; keeps the higher-resolution/larger copy."""
    n = len(clips)
    if n < 2:
        return clips, []

    needs_hash = [False] * n
    for i in range(n):
        if not clips[i].has_video or clips[i].duration <= 0.2:
            continue
        for j in range(i + 1, n):
            if not clips[j].has_video or clips[j].duration <= 0.2:
                continue
            d1, d2 = clips[i].duration, clips[j].duration
            if abs(d1 - d2) <= 0.5 and (min(d1, d2) / max(d1, d2)) >= 0.98:
                needs_hash[i] = True
                needs_hash[j] = True

    hashes = [_clip_3pt_dhash(clips[i]) if needs_hash[i] else None for i in range(n)]
    dropped_of: dict[int, int] = {}

    for i in range(n):
        if i in dropped_of or hashes[i] is None:
            continue
        hi = hashes[i]
        for j in range(i + 1, n):
            if j in dropped_of or hashes[j] is None:
                continue
            d1, d2 = clips[i].duration, clips[j].duration
            if abs(d1 - d2) <= 0.5 and (min(d1, d2) / max(d1, d2)) >= 0.98 and _hashes_match(hi, hashes[j]):
                if _quality_rank(clips[i], i) >= _quality_rank(clips[j], j):
                    dropped_of[j] = i
                else:
                    dropped_of[i] = j
                    break

    kept_map: dict[int, Clip] = {i: clips[i] for i in range(n) if i not in dropped_of}
    skipped: list[SkippedDuplicate] = []
    for i, parent in sorted(dropped_of.items()):
        steps = 0
        while parent in dropped_of and steps < n:
            parent = dropped_of[parent]
            steps += 1
        orig = kept_map[parent].path if parent in kept_map else clips[parent].path
        skipped.append(SkippedDuplicate(
            path=clips[i].path,
            duplicate_of=orig,
            kind="visual",
            bytes=clips[i].file_size,
        ))
    return [kept_map[i] for i in sorted(kept_map)], skipped
