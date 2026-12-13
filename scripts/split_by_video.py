"""Step 2b: decide which videos are for training and which for validation.

Example:
    python scripts/split_by_video.py data/frames --val-fraction 0.2
Writes data/splits.json.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roadscene.frames import split_by_video  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames", type=Path, help="folder made by extract_frames.py")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data/splits.json"))
    args = p.parse_args()

    names = [d.name for d in args.frames.iterdir() if d.is_dir()]
    split = split_by_video(names, args.val_fraction, args.seed)
    args.out.write_text(json.dumps(split, indent=2))
    print(f"train videos: {split['train']}\nval videos:   {split['val']}\nSaved {args.out}")


if __name__ == "__main__":
    main()
