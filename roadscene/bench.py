"""Pure-Python helpers for the FPS benchmark (no GPU needed, so they are unit-tested)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def letterbox(img_bgr: np.ndarray, size: int = 640) -> np.ndarray:
    """Resize keeping aspect ratio, pad with grey to size x size, return float32 NCHW RGB 0-1.

    Same preprocessing YOLO uses, so the benchmark (and INT8 calibration) see realistic input.
    """
    h, w = img_bgr.shape[:2]
    scale = size / max(h, w)
    nh, nw = round(h * scale), round(w * scale)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    rgb = canvas[:, :, ::-1]
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def load_batch(folder: Path, count: int, size: int = 640, seed: int = 0) -> list[np.ndarray]:
    """Load `count` evenly-sampled images from a folder tree, preprocessed."""
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise FileNotFoundError(f"No images found under {folder}")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(files), size=min(count, len(files)), replace=False)
    out = []
    for i in sorted(pick):
        img = cv2.imread(str(files[i]))
        if img is not None:
            out.append(letterbox(img, size))
    return out


@dataclass
class Timing:
    label: str
    mean_ms: float
    p50_ms: float
    p95_ms: float
    fps: float


def summarize(label: str, times_s: list[float]) -> Timing:
    ms = np.array(times_s) * 1000.0
    return Timing(label, float(ms.mean()), float(np.percentile(ms, 50)),
                  float(np.percentile(ms, 95)), float(1000.0 / ms.mean()))


def time_backend(
    label: str,
    run: Callable[[np.ndarray], object],
    inputs: list[np.ndarray],
    warmup: int = 30,
    iters: int = 200,
    sync: Callable[[], None] = lambda: None,
) -> Timing:
    """Time run(x) per call, cycling through `inputs`.

    Warm-up first: the first calls are slow (GPU clocks ramp up, memory is allocated), and
    would make the average look worse than the steady state.
    `sync` waits for the GPU to finish; without it we would time only the launch, not the work.
    """
    for i in range(warmup):
        run(inputs[i % len(inputs)])
    sync()
    times = []
    for i in range(iters):
        x = inputs[i % len(inputs)]
        t0 = time.perf_counter()
        run(x)
        sync()
        times.append(time.perf_counter() - t0)
    return summarize(label, times)


def results_table(rows: list[Timing], baseline: str | None = None) -> str:
    """Markdown table. Speed-up is relative to the row whose label == baseline (default: first)."""
    base = next((r for r in rows if r.label == baseline), rows[0])
    lines = ["| Backend | Mean ms | p50 ms | p95 ms | FPS | Speed-up |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.label} | {r.mean_ms:.2f} | {r.p50_ms:.2f} | {r.p95_ms:.2f} "
                     f"| {r.fps:.1f} | {r.fps / base.fps:.2f}x |")
    return "\n".join(lines)
