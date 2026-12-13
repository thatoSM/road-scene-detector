"""Step 6a: blur faces and number plates in every frame. Run this BEFORE publishing anything.

First look without writing anything:
    python scripts/blur_frames.py data/frames --dry-run --plate-model models/privacy/plate.onnx
Then for real (originals are never changed):
    python scripts/blur_frames.py data/frames --out data/blurred --plate-model models/privacy/plate.onnx
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roadscene.privacy import OnnxBoxDetector, YuNetFaceDetector, process_folder  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frames", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/blurred"))
    p.add_argument("--dry-run", action="store_true", help="only detect and write a report")
    p.add_argument("--report", type=Path, default=Path("data/privacy_report.json"))
    p.add_argument("--face-model", type=Path, default=Path("models/privacy/face_detection_yunet.onnx"))
    p.add_argument("--plate-model", type=Path, help="single-class YOLO-style ONNX plate detector")
    p.add_argument("--no-plates", action="store_true",
                   help="skip plates (verify_release.py will then fail unless you allow it)")
    p.add_argument("--face-score", type=float, default=0.3, help="lower = blur more")
    p.add_argument("--plate-score", type=float, default=0.25, help="lower = blur more")
    p.add_argument("--pad", type=float, default=0.3, help="grow each box by this fraction")
    args = p.parse_args()

    if not args.face_model.exists():
        sys.exit(f"Face model not found: {args.face_model}\nRun: python scripts/fetch_privacy_models.py")
    detectors = [YuNetFaceDetector(args.face_model, args.face_score)]
    if args.plate_model:
        detectors.append(OnnxBoxDetector(args.plate_model, "plate", args.plate_score))
    elif not args.no_plates:
        sys.exit("No --plate-model given. Pass one (see docs/POPIA.md), or --no-plates to skip on purpose.")

    report = process_folder(args.frames, None if args.dry_run else args.out, detectors, args.pad)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    t = report["totals"]
    print(f"{t['images']} images | {t['faces']} faces | {t['plates']} plates | "
          f"{t['needs_review']} images to eyeball (low-confidence hits)")
    print(f"Report: {args.report}" + ("" if args.dry_run else f" | Blurred copies: {args.out}"))


if __name__ == "__main__":
    main()
