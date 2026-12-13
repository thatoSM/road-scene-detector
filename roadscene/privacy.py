"""Find faces and number plates in frames and blur them (POPIA: do this BEFORE publishing).

Design: be conservative. We blur when the detector is only a little bit sure
(low score threshold), because a missed face is worse than a needlessly blurred bush.
Detectors are small classes with one method, so tests can swap in a fake one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    score: float
    kind: str  # "face" or "plate"


class Detector(Protocol):
    kind: str

    def detect(self, img_bgr: np.ndarray) -> list[Detection]: ...


def pad_box(d: Detection, shape: tuple[int, ...], pad: float = 0.3) -> tuple[int, int, int, int]:
    """Grow a box by `pad` on every side (detectors cut tight; hair, plate frames and ears stay visible)
    and clip it to the image. Returns x1, y1, x2, y2."""
    ih, iw = shape[:2]
    px, py = d.w * pad, d.h * pad
    x1, y1 = max(0, int(d.x - px)), max(0, int(d.y - py))
    x2, y2 = min(iw, int(d.x + d.w + px)), min(ih, int(d.y + d.h + py))
    return x1, y1, x2, y2


def blur_region(img: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Destroy detail inside box, in place.

    Pixelate first (throws the detail away for good), then Gaussian-smooth the blocks.
    A plain Gaussian blur alone can sometimes be partly reversed; pixelation cannot.
    """
    x1, y1, x2, y2 = box
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    small = cv2.resize(roi, (max(1, w // 12), max(1, h // 12)), interpolation=cv2.INTER_AREA)
    blocky = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    k = max(3, (min(w, h) // 4) | 1)  # odd kernel size
    img[y1:y2, x1:x2] = cv2.GaussianBlur(blocky, (k, k), 0)


def blur_image(
    img: np.ndarray, detectors: list[Detector], pad: float = 0.3
) -> tuple[np.ndarray, list[Detection]]:
    """Return a blurred copy of img and the detections that were blurred."""
    out = img.copy()
    found: list[Detection] = []
    for det in detectors:
        found.extend(det.detect(img))  # always detect on the ORIGINAL, not on already-blurred pixels
    for d in found:
        blur_region(out, pad_box(d, img.shape, pad))
    return out, found


# ---------- real detectors ----------

class YuNetFaceDetector:
    """OpenCV's built-in YuNet face detector (MIT licence). Needs the .onnx file, see fetch script."""

    kind = "face"

    def __init__(self, model_path: Path, score_threshold: float = 0.3):
        # 0.3 is far below YuNet's default 0.9 on purpose: we prefer false blurs to missed faces.
        self.det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score_threshold, 0.3, 5000)

    def detect(self, img_bgr: np.ndarray) -> list[Detection]:
        h, w = img_bgr.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(img_bgr)
        if faces is None:
            return []
        return [Detection(int(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[-1]), "face") for f in faces]


def decode_yolo_output(
    out: np.ndarray, ratio: float, pad: tuple[float, float], conf: float
) -> list[tuple[float, float, float, float, float]]:
    """Turn a YOLO ONNX output into (x1, y1, x2, y2, score) in ORIGINAL image pixels, before NMS.

    Handles the layouts you meet in practice:
      (1, 4+nc, N)  classic YOLOv8-style, boxes are centre x, y, w, h
      (1, N, 4+nc)  same, transposed
      (1, N, 6)     "end-to-end" export (YOLO26): x1, y1, x2, y2, score, class
    """
    a = np.squeeze(out, 0)
    if a.shape[0] < a.shape[1]:          # channels-first -> make it rows of detections
        a = a.T
    if a.shape[1] == 6 and a.shape[0] <= 1000:
        xyxy, scores = a[:, :4].copy(), a[:, 4]
    else:
        scores = a[:, 4:].max(axis=1)
        cx, cy, w, h = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    keep = scores >= conf
    xyxy, scores = xyxy[keep], scores[keep]
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad[0]) / ratio
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad[1]) / ratio
    return [(*map(float, b), float(s)) for b, s in zip(xyxy, scores, strict=True)]


class OnnxBoxDetector:
    """Any single-class YOLO-style ONNX detector (used for number plates), run with OpenCV's DNN.

    There is no plate model bundled: you pick one and check its licence yourself (docs/POPIA.md).
    """

    def __init__(self, model_path: Path, kind: str = "plate", conf: float = 0.25, size: int = 640):
        self.kind, self.conf, self.size = kind, conf, size
        self.net = cv2.dnn.readNetFromONNX(str(model_path))

    def detect(self, img_bgr: np.ndarray) -> list[Detection]:
        h, w = img_bgr.shape[:2]
        ratio = self.size / max(h, w)
        nh, nw = round(h * ratio), round(w * ratio)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[top:top + nh, left:left + nw] = cv2.resize(img_bgr, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.size, self.size), swapRB=True)
        self.net.setInput(blob)
        raw = decode_yolo_output(self.net.forward(), ratio, (left, top), self.conf)
        if not raw:
            return []
        boxes = [[int(x1), int(y1), int(x2 - x1), int(y2 - y1)] for x1, y1, x2, y2, _ in raw]
        idx = cv2.dnn.NMSBoxes(boxes, [r[4] for r in raw], self.conf, 0.5)
        return [Detection(*boxes[i], raw[i][4], self.kind) for i in np.array(idx).flatten()]


# ---------- batch processing ----------

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def process_folder(
    src: Path,
    dst: Path | None,
    detectors: list[Detector],
    pad: float = 0.3,
    jpg_quality: int = 92,
    review_below: float = 0.6,
) -> dict:
    """Blur every image under src into dst (same sub-folders). dst=None is a dry run: nothing is written.

    cv2.imwrite writes a fresh JPEG with NO metadata, so GPS coordinates in the EXIF of the original
    are dropped automatically. That matters as much as faces.
    Returns the report (also what we save as the privacy manifest).
    """
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    report: dict = {
        "dry_run": dst is None,
        "kinds_checked": sorted({d.kind for d in detectors}),
        "totals": {"images": 0, "faces": 0, "plates": 0, "images_with_detections": 0, "needs_review": 0},
        "images": {},
    }
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            report["images"][f.name] = {"error": "unreadable"}
            continue
        out, dets = blur_image(img, detectors, pad)
        entry: dict = {
            "src": str(f.relative_to(src)),
            "detections": [asdict(d) for d in dets],
            # low-confidence hits are blurred too, but listed so a human can glance at them
            "needs_review": any(d.score < review_below for d in dets),
        }
        if dst is not None:
            target = dst / f.relative_to(src).with_suffix(".jpg")
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), out, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
            entry["sha256"] = sha256_file(target)
        t = report["totals"]
        t["images"] += 1
        t["faces"] += sum(d.kind == "face" for d in dets)
        t["plates"] += sum(d.kind == "plate" for d in dets)
        t["images_with_detections"] += bool(dets)
        t["needs_review"] += entry["needs_review"]
        report["images"][f.name] = entry
    if dst is not None:
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "_privacy.json").write_text(json.dumps(report, indent=2))
    return report
