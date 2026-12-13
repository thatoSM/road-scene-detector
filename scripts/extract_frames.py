"""Step 2: turn phone videos into a pile of frames to label.

Example:
    python scripts/extract_frames.py data/videos --out data/frames --every 15
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roadscene.frames import extract_video, find_videos  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("videos", type=Path, help="folder with your phone videos")
    p.add_argument("--out", type=Path, default=Path("data/frames"))
    p.add_argument("--every", type=int, default=15,
                   help="keep every Nth frame (15 = 2 per second at 30 fps)")
    p.add_argument("--blur-threshold", type=float, default=60.0,
                   help="frames sharper than this are kept; raise it to be pickier")
    p.add_argument("--dup-threshold", type=float, default=4.0,
                   help="skip a frame if it differs from the last saved one by less than this")
    p.add_argument("--max-width", type=int, default=1280, help="0 = keep original size")
    args = p.parse_args()

    videos = find_videos(args.videos)
    if not videos:
        sys.exit(f"No videos found in {args.videos}")
    total = 0
    for v in videos:
        s = extract_video(v, args.out, args.every, args.blur_threshold,
                          args.dup_threshold, args.max_width)
        total += s.saved
        print(f"{v.name}: read {s.frames_read}, saved {s.saved}, "
              f"blurry {s.skipped_blurry}, duplicates {s.skipped_duplicate}")
    print(f"Done: {total} frames in {args.out}")


if __name__ == "__main__":
    main()
