"""Helpers for the openpilot study lesson (docs/OPENPILOT_LESSON.md). No GPU or network needed to test them.

Safety rules baked in here (see the lesson): downloads are capped at 500 MB and go to ONE folder you can
delete (data/openpilot); models run on CPU unless you opt in to the GPU in .env.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable
from pathlib import Path

DEFAULT_CAP_MB = 500
DOWNLOAD_DIR = Path("data") / "openpilot"
GPU_TEMP_WARN_C = 80

# openpilot route names look like "a2a0ccea32023010|2023-07-27--13-01-19" (device id | start time).
_ROUTE_RE = re.compile(
    r"^(?P<dongle>[0-9a-f]{16})[|/](?P<stamp>\d{4}-\d{2}-\d{2}--\d{2}-\d{2}-\d{2})(?:/(?P<sel>[-\d:]+))?$"
)


def parse_route(text: str) -> tuple[str, str, str | None]:
    """'dongle|stamp' or 'dongle|stamp/4:6' -> (dongle, stamp, selector or None)."""
    m = _ROUTE_RE.match(text.strip())
    if not m:
        raise ValueError(
            f"Not an openpilot route name: {text!r} (expected 0123456789abcdef|2023-07-27--13-01-19)"
        )
    return m["dongle"], m["stamp"], m["sel"]


def select_segments(selector: str | None, total: int) -> list[int]:
    """Python-slice style segment picking, like openpilot's tools: '4', '4:6', ':5', '1:', '-1'."""
    if total <= 0:
        return []
    if selector is None:
        return list(range(total))
    if ":" not in selector:
        i = int(selector)
        i = total + i if i < 0 else i
        if not 0 <= i < total:
            raise ValueError(f"segment {selector} out of range (route has {total} segments)")
        return [i]
    a, _, b = selector.partition(":")
    return list(range(total))[slice(int(a) if a else None, int(b) if b else None)]


def total_mb(sizes_bytes: Iterable[int]) -> float:
    return sum(sizes_bytes) / 1_000_000


def check_budget(sizes_bytes: Iterable[int], cap_mb: float = DEFAULT_CAP_MB) -> tuple[bool, float]:
    """(ok to download without asking, total MB). Callers treat an unknown size as over the cap."""
    mb = total_mb(sizes_bytes)
    return mb <= cap_mb, mb


def read_env_file(path: Path = Path(".env")) -> dict[str, str]:
    """Tiny .env reader (KEY=value lines, # comments) so the lesson needs no extra package."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip().strip("\"'")
    return out


def gpu_opt_in(env: dict[str, str]) -> bool:
    """GPU is used ONLY when .env (or the environment) says ROADSCENE_GPU=1."""
    return env.get("ROADSCENE_GPU", "0").strip().lower() in {"1", "true", "yes"}


def gpu_temp_c() -> int | None:
    """GPU temperature in Celsius via nvidia-smi, or None if it is not available."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.split()
        return int(out[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def too_hot(temp_c: int | None) -> bool:
    return temp_c is not None and temp_c >= GPU_TEMP_WARN_C


def summarise_counts(per_frame: list[list[int]], names: list[str]) -> dict[str, dict[str, float]]:
    """per_frame: class ids per frame -> per class {'total', 'frames_with', 'share_of_frames'}."""
    n = len(per_frame)
    out: dict[str, dict[str, float]] = {}
    for cid, name in enumerate(names):
        total = sum(ids.count(cid) for ids in per_frame)
        with_ = sum(1 for ids in per_frame if cid in ids)
        out[name] = {"total": total, "frames_with": with_, "share_of_frames": with_ / n if n else 0.0}
    return out


def summary_markdown(
    counts: dict[str, dict[str, float]], n_frames: int, mean_ms: float, provider: str
) -> str:
    head = f"Frames: {n_frames} on `{provider}`."
    if mean_ms > 0:
        head = f"Frames: {n_frames}, mean {mean_ms:.1f} ms/frame ({1000 / mean_ms:.1f} FPS) on `{provider}`."
    lines = [
        head,
        "",
        "| Class | Boxes | Frames with it | Share of frames |",
        "|---|---|---|---|",
    ]
    for name, c in counts.items():
        lines.append(f"| {name} | {int(c['total'])} | {int(c['frames_with'])} | {c['share_of_frames']:.0%} |")
    return "\n".join(lines)


# ---------- finding and sizing a public route (needs internet; the parsing is unit-tested) ----------

# UNVERIFIED from the cloud sandbox (comma's hosts are blocked there): this is the endpoint openpilot's own
# tools/lib/route.py uses. If it 404s, see docs/OPENPILOT_LESSON.md "If the size check fails".
FILES_API = "https://api.commadotai.com/v1/route/{route}/files"
SMALL_KINDS = ("qlogs", "qcameras")  # decimated logs + low-res video: the small ones


def files_api_url(route: str) -> str:
    from urllib.parse import quote

    dongle, stamp, _ = parse_route(route)
    return FILES_API.format(route=quote(f"{dongle}|{stamp}", safe=""))


def pick_files(listing: dict, kinds: Iterable[str], selector: str | None) -> list[tuple[int, str, str]]:
    """listing = the JSON from the files API. -> [(segment, kind, url)] for the chosen segments."""
    total = max((len(listing.get(k) or []) for k in kinds), default=0)
    wanted = set(select_segments(selector, total))
    out = []
    for kind in kinds:
        for seg, url in enumerate(listing.get(kind) or []):
            if url and seg in wanted:
                out.append((seg, kind, url))
    return out


def head_size(url: str, timeout: float = 20) -> int | None:
    """Size in bytes from a HEAD request (no download), or None if the server does not say."""
    import urllib.request

    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (https URL from the files API)
        length = r.headers.get("Content-Length")
    return int(length) if length else None
