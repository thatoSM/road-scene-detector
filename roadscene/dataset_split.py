"""Train / val / test split BY VIDEO, plus the manifest and the checks that keep the split honest."""

from __future__ import annotations

import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

from roadscene.classes import CLASSES
from roadscene.labelstudio import video_of

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")


def split_three_way(
    names: list[str], ratios: tuple[float, float, float] = (0.7, 0.15, 0.15), seed: int = 0
) -> dict[str, list[str]]:
    """Shuffle whole videos with a fixed seed and cut them into train/val/test.

    Fixed seed + sorted input = the same split every time, on every machine.
    Every split gets at least one video, so you need at least 3 videos.
    """
    names = sorted(set(names))
    if len(names) < 3:
        raise ValueError("Need at least 3 videos for train/val/test.")
    if abs(sum(ratios) - 1.0) > 1e-6 or min(ratios) <= 0:
        raise ValueError("ratios must be positive and add up to 1.0")
    rng = random.Random(seed)
    shuffled = names[:]
    rng.shuffle(shuffled)
    n = len(names)
    n_val = max(1, round(n * ratios[1]))
    n_test = max(1, round(n * ratios[2]))
    n_train = n - n_val - n_test
    if n_train < 1:  # tiny datasets: keep one video for training, shrink val/test
        n_val = n_test = 1
        n_train = n - 2
    return {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train:n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val:]),
    }


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_manifest(yolo_dir: Path, class_names: list[str] | None = None) -> list[dict]:
    """One row per image: name, video, split, number of boxes, and a count column per class."""
    class_names = class_names or CLASSES
    rows = []
    for split in SPLITS:
        img_dir, lbl_dir = yolo_dir / "images" / split, yolo_dir / "labels" / split
        if not img_dir.is_dir():
            continue
        for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
            counts = Counter()
            lbl = lbl_dir / f"{img.stem}.txt"
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    if line.strip():
                        counts[class_names[int(line.split()[0])]] += 1
            rows.append({
                "image": img.name, "video": video_of(img.name), "split": split,
                "boxes": sum(counts.values()), "sha256": _sha(img),
                **{c: counts[c] for c in class_names},
            })
    return rows


def summarize(rows: list[dict], class_names: list[str] | None = None) -> dict[str, dict]:
    """Per split: images, videos, background images, boxes per class."""
    class_names = class_names or CLASSES
    out = {s: {"images": 0, "videos": set(), "background": 0, "classes": dict.fromkeys(class_names, 0)}
           for s in SPLITS}
    for r in rows:
        s = out[r["split"]]
        s["images"] += 1
        s["videos"].add(r["video"])
        s["background"] += r["boxes"] == 0
        for c in class_names:
            s["classes"][c] += r[c]
    for s in out.values():
        s["videos"] = len(s["videos"])
    return out


def check_manifest(rows: list[dict], class_names: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors must block a release."""
    class_names = class_names or CLASSES
    errors: list[str] = []
    warnings: list[str] = []

    splits_of_video = defaultdict(set)
    splits_of_hash = defaultdict(set)
    for r in rows:
        splits_of_video[r["video"]].add(r["split"])
        splits_of_hash[r["sha256"]].add(r["split"])
    for v, ss in sorted(splits_of_video.items()):
        if len(ss) > 1:
            errors.append(f"LEAK: video {v!r} appears in {sorted(ss)}")
    if sum(len(ss) > 1 for ss in splits_of_hash.values()):
        errors.append("LEAK: identical image files appear in more than one split")

    summary = summarize(rows, class_names)
    for split in SPLITS:
        if summary[split]["images"] == 0:
            errors.append(f"split {split!r} has no images")
            continue
        for c, n in summary[split]["classes"].items():
            if n == 0:
                msg = f"class {c!r} has 0 boxes in {split}"
                # An empty class in train is a weak model; in val/test the score for it is meaningless.
                (warnings if split == "train" else errors).append(msg)
            elif split != "train" and n < 20:
                warnings.append(f"class {c!r} has only {n} boxes in {split}: its AP will be noisy")
    return errors, warnings


def write_manifest(rows: list[dict], path: Path, class_names: list[str] | None = None) -> None:
    class_names = class_names or CLASSES
    fields = ["image", "video", "split", "boxes", *class_names, "sha256"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def summary_markdown(summary: dict[str, dict]) -> str:
    classes = list(next(iter(summary.values()))["classes"])
    lines = ["| Split | Videos | Images | Background | " + " | ".join(classes) + " |",
             "|---|---|---|---|" + "---|" * len(classes)]
    for split, s in summary.items():
        lines.append(f"| {split} | {s['videos']} | {s['images']} | {s['background']} | "
                     + " | ".join(str(s["classes"][c]) for c in classes) + " |")
    return "\n".join(lines)
