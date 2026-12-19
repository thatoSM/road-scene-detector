"""Lesson step: run YOUR YOLO model on an openpilot route's road-camera video (qcamera.ts).

    python scripts\\yolo_on_route.py data\\openpilot\\<route>\\0_qcamera.ts --weights models\\best.onnx

CPU by default. To use the GPU put  ROADSCENE_GPU=1  in a file called .env (see docs/OPENPILOT_LESSON.md).
Writes data\\openpilot\\yolo_out\\<video>_yolo.mp4 and prints a per-class table + ms per frame.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roadscene.classes import CLASSES  # noqa: E402
from roadscene.evalbench import OnnxPredictor  # noqa: E402
from roadscene.openpilot_study import (  # noqa: E402
    DOWNLOAD_DIR,
    gpu_opt_in,
    gpu_temp_c,
    read_env_file,
    summarise_counts,
    summary_markdown,
    too_hot,
)

COLOURS = [(0, 200, 255), (0, 255, 0), (255, 128, 0), (0, 0, 255), (255, 0, 255), (200, 200, 0)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path, help="qcamera.ts (or any video OpenCV can open)")
    p.add_argument("--weights", type=Path, default=Path("models/best.onnx"))
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--every", type=int, default=2, help="use every Nth frame (default 2 keeps it light)")
    p.add_argument("--max-frames", type=int, default=600)
    p.add_argument("--out", type=Path, default=DOWNLOAD_DIR / "yolo_out")
    args = p.parse_args()

    use_gpu = gpu_opt_in({**read_env_file(), **os.environ})
    if use_gpu:
        t = gpu_temp_c()
        print(f"GPU opt-in is ON. GPU temperature: {t if t is not None else 'unknown'} C")
        if too_hot(t):
            sys.exit(f"GPU is at {t} C (limit 80). Let it cool down, or set ROADSCENE_GPU=0.")
    model = OnnxPredictor(args.weights, use_gpu=use_gpu)
    print("Running on", model.provider)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit("OpenCV cannot open this video. Convert it first:  ffmpeg -i in.ts -c:v libx264 out.mp4")
    fps = (cap.get(cv2.CAP_PROP_FPS) or 20.0) / args.every
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"{args.video.stem}_yolo.mp4"
    writer, per_frame, times, i = None, [], [], -1
    while len(per_frame) < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % args.every:
            continue
        t0 = time.perf_counter()
        det = model(frame)
        times.append((time.perf_counter() - t0) * 1000)
        det = det[det[:, 4] >= args.conf]
        per_frame.append([int(c) for c in det[:, 5]])
        for x1, y1, x2, y2, score, cid in det:
            cid = int(cid)
            col = COLOURS[cid % len(COLOURS)]
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            label = f"{CLASSES[cid]} {score:.2f}"
            cv2.putText(frame, label, (int(x1), max(15, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(frame)
    cap.release()
    if writer:
        writer.release()
    if not per_frame:
        sys.exit("No frames were read.")
    mean_ms = sum(times) / len(times)
    counts = summarise_counts(per_frame, list(CLASSES))
    print(summary_markdown(counts, len(per_frame), mean_ms, model.provider))
    print("\nVideo with boxes:", dest)


if __name__ == "__main__":
    main()
