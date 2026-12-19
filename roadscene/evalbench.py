"""Model-agnostic detection benchmark: same images, same metric code for EVERY model.

Why our own evaluator instead of each tool's built-in one? Ultralytics, ONNX Runtime and others
count slightly differently, so their numbers can't be compared. Here one function scores them all.
The metric follows COCO/Ultralytics: AP with 101-point interpolation, averaged over IoU 0.50:0.05:0.95.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from roadscene.bench import summarize
from roadscene.classes import CLASSES

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
SCHEMA = "roadscene-benchmark/v1"

# A predictor takes a BGR image and returns an (N, 6) array: x1, y1, x2, y2, score, class_id (pixels).
Predictor = Callable[[np.ndarray], np.ndarray]


# ---------- ground truth ----------

def load_split(dataset_dir: Path, split: str = "test") -> list[tuple[Path, np.ndarray]]:
    """Return [(image path, gt array (M, 5): x1, y1, x2, y2, class_id in pixels)] for a YOLO-format split."""
    img_dir, lbl_dir = dataset_dir / "images" / split, dataset_dir / "labels" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"No such split folder: {img_dir}")
    out = []
    for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        h, w = cv2.imread(str(img)).shape[:2]
        rows = []
        lbl = lbl_dir / f"{img.stem}.txt"
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                if line.strip():
                    c, cx, cy, bw, bh = line.split()[:5]
                    cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                    rows.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, int(c)])
        out.append((img, np.array(rows, dtype=np.float64).reshape(-1, 5)))
    return out


# ---------- metrics ----------

def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N,4) and every box in b (M,4), xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-12)


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO-style AP: mean over 101 recall levels of the best precision reachable at that recall or more."""
    if len(recall) == 0:
        return 0.0
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))  # precision never rises as recall grows
    idx = np.searchsorted(mrec, np.linspace(0, 1, 101), side="left")
    return float(mpre[idx].mean())  # recall levels never reached read the final 0 -> count as 0


def _match_class(
    preds: list[np.ndarray], gts: list[np.ndarray], cls: int, thr: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Greedy matching for one class and one IoU threshold.

    Returns (scores, is_true_positive) of every prediction sorted by score, and the GT count.
    A GT box can be claimed once; a second prediction on it is a false positive (duplicate).
    """
    scores, tps = [], []
    n_gt = 0
    for p, g in zip(preds, gts, strict=True):
        pc = p[p[:, 5] == cls] if len(p) else p.reshape(0, 6)
        gc = g[g[:, 4] == cls][:, :4]
        n_gt += len(gc)
        order = np.argsort(-pc[:, 4])
        pc = pc[order]
        ious = iou_matrix(pc[:, :4], gc)
        used = np.zeros(len(gc), bool)
        for i in range(len(pc)):
            hit = False
            if len(gc):
                cand = np.where(~used & (ious[i] >= thr))[0]
                if len(cand):
                    used[cand[np.argmax(ious[i, cand])]] = True
                    hit = True
            scores.append(pc[i, 4])
            tps.append(hit)
    order = np.argsort(-np.array(scores, dtype=float), kind="stable")
    return np.array(scores, dtype=float)[order], np.array(tps, dtype=bool)[order], n_gt


def evaluate(
    preds: list[np.ndarray], gts: list[np.ndarray], class_names: list[str] | None = None
) -> dict:
    """Compute mAP50, mAP50-95, precision, recall (overall and per class)."""
    class_names = class_names or CLASSES
    per_class: dict[str, dict] = {}
    for cid, name in enumerate(class_names):
        aps = []
        n_gt = 0
        extra: dict = {}
        for k, thr in enumerate(IOU_THRESHOLDS):
            scores, tp, n_gt = _match_class(preds, gts, cid, thr)
            if n_gt == 0:
                aps.append(float("nan"))
                continue
            ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
            rec = ctp / n_gt if len(tp) else np.zeros(0)
            prec = ctp / np.maximum(ctp + cfp, 1) if len(tp) else np.zeros(0)
            aps.append(average_precision(rec, prec))
            if k == 0 and len(tp):  # precision/recall at the confidence with the best F1 (IoU 0.5)
                f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
                best = int(np.argmax(f1))
                extra = {"precision": float(prec[best]), "recall": float(rec[best])}
        if n_gt == 0:
            per_class[name] = {"boxes": 0, "ap50": None, "ap50_95": None, "precision": None, "recall": None}
        else:
            per_class[name] = {
                "boxes": int(n_gt), "ap50": aps[0], "ap50_95": float(np.mean(aps)),
                "precision": extra.get("precision", 0.0), "recall": extra.get("recall", 0.0),
            }

    def mean(key: str) -> float | None:
        vals = [v[key] for v in per_class.values() if v[key] is not None]
        return float(np.mean(vals)) if vals else None

    return {"map50": mean("ap50"), "map50_95": mean("ap50_95"),
            "precision": mean("precision"), "recall": mean("recall"), "per_class": per_class}


# ---------- decoding model output ----------

def nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_thr: float = 0.7) -> np.ndarray:
    """Per-class non-maximum suppression. Returns indices to keep."""
    keep: list[int] = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        idx = idx[np.argsort(-scores[idx])]
        while len(idx):
            i = idx[0]
            keep.append(int(i))
            if len(idx) == 1:
                break
            rest = idx[1:]
            idx = rest[iou_matrix(boxes[i:i + 1], boxes[rest])[0] < iou_thr]
    return np.array(sorted(keep, key=lambda i: -scores[i]), dtype=int)


def decode_detections(
    out: np.ndarray, ratio: float, pad: tuple[float, float], conf: float = 0.001, iou_thr: float = 0.7
) -> np.ndarray:
    """YOLO ONNX output -> (N, 6) x1, y1, x2, y2, score, class in ORIGINAL pixels.

    Layouts: (1, 4+nc, N) and (1, N, 4+nc) centre-box with per-class scores (NMS applied here),
    and (1, N, 6) end-to-end export x1, y1, x2, y2, score, class (already de-duplicated).
    conf is tiny on purpose: mAP needs the whole precision-recall curve, not only confident boxes.
    """
    a = np.squeeze(out, 0).astype(np.float64)
    if a.shape[0] < a.shape[1]:
        a = a.T
    if a.shape[1] == 6 and a.shape[0] <= 1000:
        xyxy, scores, classes = a[:, :4].copy(), a[:, 4], a[:, 5].astype(int)
        keep = scores >= conf
        xyxy, scores, classes = xyxy[keep], scores[keep], classes[keep]
    else:
        cls_scores = a[:, 4:]
        classes, scores = cls_scores.argmax(1), cls_scores.max(1)
        keep = scores >= conf
        a, classes, scores = a[keep], classes[keep], scores[keep]
        xyxy = np.stack([a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2,
                         a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2], axis=1)
        k = nms(xyxy, scores, classes, iou_thr)
        xyxy, scores, classes = xyxy[k], scores[k], classes[k]
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad[0]) / ratio
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad[1]) / ratio
    return np.column_stack([xyxy, scores, classes]) if len(scores) else np.zeros((0, 6))


# ---------- real predictors (lazy imports: only needed when you really run a model) ----------

class OnnxPredictor:
    """ONNX Runtime. Uses the GPU if onnxruntime-gpu is installed, otherwise CPU; says which in `provider`."""

    def __init__(self, path: Path, size: int = 640, use_gpu: bool | None = None):
        # use_gpu=None keeps the old behaviour (GPU if available); False forces CPU (the lesson default).
        import onnxruntime as ort  # lazy: not needed for tests or for .pt files
        have = ort.get_available_providers()
        order = ("CUDAExecutionProvider", "CPUExecutionProvider")
        if use_gpu is False:
            order = ("CPUExecutionProvider",)
        wanted = [p for p in order if p in have]
        self.sess = ort.InferenceSession(str(path), providers=wanted)
        self.provider = self.sess.get_providers()[0]
        self.input = self.sess.get_inputs()[0].name
        self.size = size

    def __call__(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        ratio = self.size / max(h, w)
        nh, nw = round(h * ratio), round(w * ratio)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
        x = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        (out,) = self.sess.run(None, {self.input: x})[:1]
        return decode_detections(out, ratio, (left, top))


class UltralyticsPredictor:
    """A .pt checkpoint through the ultralytics package."""

    provider = "ultralytics"

    def __init__(self, path: Path):
        from ultralytics import YOLO  # lazy
        self.model = YOLO(str(path))

    def __call__(self, img: np.ndarray) -> np.ndarray:
        b = self.model.predict(img, conf=0.001, iou=0.7, verbose=False)[0].boxes
        if b is None or len(b) == 0:
            return np.zeros((0, 6))
        return np.column_stack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()])


def load_predictor(weights: Path):
    if weights.suffix.lower() == ".onnx":
        return OnnxPredictor(weights)
    if weights.suffix.lower() == ".pt":
        return UltralyticsPredictor(weights)
    raise ValueError(f"Unsupported weights file {weights.suffix!r}: use .onnx or .pt")


# ---------- running + reporting ----------

def run_benchmark(
    predictor: Predictor, dataset_dir: Path, split: str = "test", name: str = "model",
    weights: Path | None = None, warmup: int = 3, class_names: list[str] | None = None,
) -> dict:
    """Run a predictor over a split, score it and time it. Returns the result dict (JSON-able)."""
    data = load_split(dataset_dir, split)
    if not data:
        raise ValueError(f"Split {split!r} has no images")
    imgs = [cv2.imread(str(p)) for p, _ in data]
    for i in range(min(warmup, len(imgs))):  # first calls are slow (lazy init, GPU clocks)
        predictor(imgs[i])
    preds, times = [], []
    for img in imgs:
        t0 = time.perf_counter()
        preds.append(np.asarray(predictor(img), dtype=np.float64).reshape(-1, 6))
        times.append(time.perf_counter() - t0)
    sha256 = hashlib.sha256(weights.read_bytes()).hexdigest() if weights and weights.is_file() else None
    gts = [g for _, g in data]
    metrics = evaluate(preds, gts, class_names)
    t = summarize("latency", times)
    return {
        "schema": SCHEMA,
        "model": {
            "name": name,
            "file": weights.name if weights else None,
            "sha256": sha256,
            "runtime": getattr(predictor, "provider", "custom"),
        },
        "dataset": {"split": split, "images": len(data),
                    "boxes": int(sum(len(g) for g in gts))},
        "metrics": metrics,
        "latency_ms": {"mean": t.mean_ms, "p50": t.p50_ms, "p95": t.p95_ms, "images_timed": len(times),
                       "note": "per image, includes preprocessing, inference and decoding"},
        "env": {"python": platform.python_version(), "machine": platform.machine(), "os": platform.system(),
                "cpu": platform.processor() or None, "date": date.today().isoformat()},
    }


def _f(v: float | None, spec: str = ".3f") -> str:
    return "n/a" if v is None else format(v, spec)


def result_markdown(res: dict) -> str:
    m, lat = res["metrics"], res["latency_ms"]
    lines = [
        f"### {res['model']['name']} on `{res['dataset']['split']}` "
        f"({res['dataset']['images']} images, {res['dataset']['boxes']} boxes)",
        "",
        "| mAP50 | mAP50-95 | Precision | Recall | Latency p50 ms | p95 ms | Runtime |",
        "|---|---|---|---|---|---|---|",
        f"| {_f(m['map50'])} | {_f(m['map50_95'])} | {_f(m['precision'])} | {_f(m['recall'])} "
        f"| {lat['p50']:.1f} | {lat['p95']:.1f} | {res['model']['runtime']} |",
        "",
        "| Class | Boxes | AP50 | AP50-95 | Precision | Recall |",
        "|---|---|---|---|---|---|",
    ]
    for c, v in m["per_class"].items():
        lines.append(f"| {c} | {v['boxes']} | {_f(v['ap50'])} | {_f(v['ap50_95'])} "
                     f"| {_f(v['precision'])} | {_f(v['recall'])} |")
    lines += ["", "Precision/recall are taken at each class's best-F1 confidence (IoU 0.5). "
              "Latency is per image including pre/post-processing; compare only on the same hardware."]
    return "\n".join(lines)


def leaderboard_markdown(results: list[dict]) -> str:
    """Rank result files by mAP50-95 (best first)."""
    ranked = sorted(results, key=lambda r: -(r["metrics"]["map50_95"] or 0))
    lines = ["| # | Model | mAP50-95 | mAP50 | Precision | Recall | p50 ms | Runtime | Split / n | Date |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(ranked, 1):
        m = r["metrics"]
        lines.append(f"| {i} | {r['model']['name']} | {_f(m['map50_95'])} | {_f(m['map50'])} "
                     f"| {_f(m['precision'])} "
                     f"| {_f(m['recall'])} | {r['latency_ms']['p50']:.1f} | {r['model']['runtime']} "
                     f"| {r['dataset']['split']} / {r['dataset']['images']} | {r['env']['date']} |")
    return "\n".join(lines)


def load_results(folder: Path) -> list[dict]:
    out = []
    for p in sorted(folder.glob("*.json")):
        d = json.loads(p.read_text())
        if d.get("schema") == SCHEMA:
            out.append(d)
    return out
