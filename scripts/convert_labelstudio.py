"""Step 3b: Label Studio JSON export -> YOLO dataset (images/, labels/, dataset.yaml).

Example:
    python scripts/convert_labelstudio.py data/labels/export.json
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roadscene.labelstudio import convert  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("export", type=Path, help="Label Studio export, format 'JSON'")
    p.add_argument("--frames", type=Path, default=Path("data/frames"))
    p.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    p.add_argument("--out", type=Path, default=Path("data/yolo"))
    args = p.parse_args()

    s = convert(args.export, args.frames, args.splits, args.out)
    print(f"Images: {s.images}  Boxes: {s.boxes}  Empty (background) images: {s.background_images}")
    print("Boxes per class:")
    for name, n in s.per_class.items():
        flag = "   <- add more examples!" if n < 150 else ""
        print(f"  {name:12s} {n}{flag}")
    if s.skipped_unlabelled:
        print(f"Skipped {s.skipped_unlabelled} tasks with no finished annotation")
    if s.dropped_tiny_boxes:
        print(f"Dropped {s.dropped_tiny_boxes} boxes smaller than 2 px")
    if s.rotated_boxes:
        print(f"WARNING: {s.rotated_boxes} rotated boxes were treated as upright. Redraw them.")
    for label, items in (("missing on disk", s.skipped_missing_file),
                         ("not in splits.json", s.skipped_not_in_split)):
        if items:
            print(f"WARNING: {len(items)} images {label}, e.g. {items[:3]}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
