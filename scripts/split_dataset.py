"""Step 2b (3-way version): choose train/val/test videos, with a fixed seed.

    python scripts/split_dataset.py data/frames --seed 0
Writes data/splits.json (same format convert_labelstudio.py already reads, now with "test").
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roadscene.dataset_split import split_three_way  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames", type=Path, help="folder made by extract_frames.py")
    p.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15),
                   metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--seed", type=int, default=0, help="keep it fixed so the split never changes")
    p.add_argument("--out", type=Path, default=Path("data/splits.json"))
    args = p.parse_args()

    names = [d.name for d in args.frames.iterdir() if d.is_dir()]
    split = split_three_way(names, tuple(args.ratios), args.seed)
    args.out.write_text(json.dumps(split, indent=2))
    for k, v in split.items():
        print(f"{k:5s} ({len(v)} videos): {v}")
    print(f"Saved {args.out}. Do not change --seed after you start labelling.")


if __name__ == "__main__":
    main()
