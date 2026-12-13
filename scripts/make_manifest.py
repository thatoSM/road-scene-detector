"""Step 7a: write manifest.csv and check the split for leaks and empty classes.

    python scripts/make_manifest.py data/yolo
Exit code 1 on errors (leakage, a class with no boxes in val/test).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roadscene.dataset_split import (  # noqa: E402
    build_manifest,
    check_manifest,
    summarize,
    summary_markdown,
    write_manifest,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("yolo", type=Path, help="folder made by convert_labelstudio.py")
    p.add_argument("--out", type=Path, help="default: <yolo>/manifest.csv")
    args = p.parse_args()

    rows = build_manifest(args.yolo)
    if not rows:
        sys.exit(f"No images found under {args.yolo}/images/<split>/")
    out = args.out or args.yolo / "manifest.csv"
    write_manifest(rows, out)
    summary = summarize(rows)
    (out.parent / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary_markdown(summary))
    errors, warnings = check_manifest(rows)
    for w in warnings:
        print("WARNING:", w)
    for e in errors:
        print("ERROR:", e)
    print(f"Wrote {out}")
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
