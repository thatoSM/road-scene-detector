"""Pull good training frames out of phone videos."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def blur_score(gray: np.ndarray) -> float:
    """Variance of the Laplacian: high = sharp edges, low = blurry."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def tiny(gray: np.ndarray) -> np.ndarray:
    # Comparing 32x32 thumbnails is fast and ignores sensor noise.
    return cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def is_near_duplicate(a: np.ndarray, b: np.ndarray, threshold: float) -> bool:
    """True if two tiny thumbnails differ by less than `threshold` (0-255 scale)."""
    return float(np.abs(a - b).mean()) < threshold


@dataclass
class ExtractStats:
    video: str
    frames_read: int = 0
    candidates: int = 0   # every Nth frame
    skipped_blurry: int = 0
    skipped_duplicate: int = 0
    saved: int = 0


def extract_video(
    video: Path,
    out_dir: Path,
    every: int = 15,
    blur_threshold: float = 60.0,
    dup_threshold: float = 4.0,
    max_width: int = 1280,
    jpg_quality: int = 92,
) -> ExtractStats:
    """Save every `every`-th frame of `video` into out_dir/<video name>/.

    Files are named <video>_<milliseconds>.jpg so you can always find the
    spot in the original clip. Blurry and near-duplicate frames are skipped.
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dest = out_dir / video.stem
    dest.mkdir(parents=True, exist_ok=True)
    stats = ExtractStats(video=video.name)
    last_tiny: np.ndarray | None = None
    idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        stats.frames_read += 1
        if idx % every:
            continue
        stats.candidates += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if blur_score(gray) < blur_threshold:
            stats.skipped_blurry += 1
            continue
        t = tiny(gray)
        if last_tiny is not None and is_near_duplicate(t, last_tiny, dup_threshold):
            stats.skipped_duplicate += 1
            continue
        last_tiny = t
        if max_width and frame.shape[1] > max_width:
            scale = max_width / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ms = int(round(idx / fps * 1000))
        path = dest / f"{video.stem}_{ms:08d}.jpg"
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
        stats.saved += 1
    cap.release()
    (dest / "_extract.json").write_text(json.dumps(asdict(stats), indent=2))
    return stats


def find_videos(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTS)


def split_by_video(
    names: list[str], val_fraction: float = 0.2, seed: int = 0
) -> dict[str, list[str]]:
    """Split whole videos into train/val.

    Neighbouring frames of one clip look almost identical. If they landed in
    both train and val, the model would be tested on frames it has basically
    seen, and the score would be fake. So we split by VIDEO, never by frame.
    """
    names = sorted(set(names))
    if len(names) < 2:
        raise ValueError("Need at least 2 videos to make a train/val split.")
    rng = random.Random(seed)
    shuffled = names[:]
    rng.shuffle(shuffled)
    n_val = min(max(1, round(len(names) * val_fraction)), len(names) - 1)
    return {"train": sorted(shuffled[n_val:]), "val": sorted(shuffled[:n_val])}
