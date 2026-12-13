"""Convert a Label Studio JSON export into a YOLO dataset folder."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import yaml

from roadscene.classes import CLASSES


@dataclass
class ConvertStats:
    images: int = 0
    boxes: int = 0
    background_images: int = 0       # labelled "nothing here" on purpose
    skipped_unlabelled: int = 0      # task has no finished annotation
    skipped_missing_file: list[str] = field(default_factory=list)
    skipped_not_in_split: list[str] = field(default_factory=list)
    dropped_tiny_boxes: int = 0
    rotated_boxes: int = 0
    per_class: dict[str, int] = field(default_factory=dict)


def image_name(task: dict) -> str:
    """Get the bare file name from a task's image field.

    Handles /data/local-files/?d=frames/vid/vid_00000333.jpg and uploads like
    /data/upload/3/ab12cd34-vid_00000333.jpg (Label Studio adds an 8-char prefix).
    """
    raw = task["data"]["image"]
    parsed = urlparse(raw)
    if "d" in parse_qs(parsed.query):
        raw = parse_qs(parsed.query)["d"][0]
    else:
        raw = parsed.path
    return Path(unquote(raw).replace("\\", "/")).name


def video_of(file_name: str) -> str:
    # Frame names are <video>_<milliseconds>.jpg; the video name may contain underscores.
    return Path(file_name).stem.rsplit("_", 1)[0]


def index_frames(frames_dir: Path) -> dict[str, Path]:
    return {p.name: p for p in frames_dir.rglob("*.jpg")}


def resolve_file(name: str, index: dict[str, Path]) -> Path | None:
    if name in index:
        return index[name]
    stripped = re.sub(r"^[0-9a-f]{8}-", "", name)  # upload prefix
    return index.get(stripped)


def best_annotation(task: dict) -> dict | None:
    """Latest annotation that was not skipped/cancelled."""
    done = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    return done[-1] if done else None


def to_yolo_line(result: dict, class_names: list[str]) -> tuple[str | None, str]:
    """One Label Studio box -> 'class cx cy w h' (all 0-1). Returns (line, status)."""
    v = result["value"]
    label = v["rectanglelabels"][0]
    if label not in class_names:
        raise ValueError(f"Unknown label {label!r}. Allowed: {class_names}")
    # Label Studio gives x,y = top-left corner and sizes, in PERCENT of the image.
    x1, y1 = max(v["x"], 0.0), max(v["y"], 0.0)
    x2, y2 = min(v["x"] + v["width"], 100.0), min(v["y"] + v["height"], 100.0)
    w, h = (x2 - x1) / 100, (y2 - y1) / 100
    ow, oh = result.get("original_width", 1), result.get("original_height", 1)
    if w * ow < 2 or h * oh < 2:  # smaller than 2 px is a mis-click, not an object
        return None, "tiny"
    cx, cy = (x1 + x2) / 200, (y1 + y2) / 200
    status = "rotated" if abs(v.get("rotation", 0)) > 0.5 else "ok"
    return f"{class_names.index(label)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}", status


def convert(
    export_json: Path,
    frames_dir: Path,
    splits_json: Path,
    out_dir: Path,
    class_names: list[str] | None = None,
) -> ConvertStats:
    class_names = class_names or CLASSES
    tasks = json.loads(export_json.read_text(encoding="utf-8"))
    splits = json.loads(splits_json.read_text())
    split_of = {v: s for s, vids in splits.items() for v in vids}
    index = index_frames(frames_dir)
    stats = ConvertStats(per_class=dict.fromkeys(class_names, 0))
    out_dir.mkdir(parents=True, exist_ok=True)

    for task in tasks:
        ann = best_annotation(task)
        if ann is None:
            stats.skipped_unlabelled += 1
            continue
        name = image_name(task)
        src = resolve_file(name, index)
        if src is None:
            stats.skipped_missing_file.append(name)
            continue
        split = split_of.get(video_of(src.name))
        if split is None:
            stats.skipped_not_in_split.append(src.name)
            continue

        lines = []
        for r in ann["result"]:
            if r.get("type") != "rectanglelabels":
                continue
            line, status = to_yolo_line(r, class_names)
            if line is None:
                stats.dropped_tiny_boxes += 1
                continue
            if status == "rotated":
                stats.rotated_boxes += 1
            lines.append(line)
            stats.per_class[class_names[int(line.split()[0])]] += 1

        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, img_dir / src.name)
        (lbl_dir / f"{src.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        stats.images += 1
        stats.boxes += len(lines)
        stats.background_images += not lines

    (out_dir / "dataset.yaml").write_text(yaml.safe_dump({
        "path": ".",  # relative to this file; the Kaggle notebook rewrites it
        "train": "images/train",
        "val": "images/val",
        **({"test": "images/test"} if (out_dir / "images" / "test").is_dir() else {}),
        "names": dict(enumerate(class_names)),
    }, sort_keys=False))
    return stats
