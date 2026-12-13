"""Step 6b: the publish gate. Exit code 1 (and a list of problems) if anything is unsafe.

    python scripts/verify_release.py release --originals data/frames
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roadscene.release_check import verify_release  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("--originals", type=Path, help="your un-blurred frames folder, to catch copies")
    p.add_argument("--allow-no-plates", action="store_true")
    args = p.parse_args()
    problems = verify_release(args.release, args.originals, args.allow_no_plates)
    if problems:
        print("RELEASE BLOCKED:")
        for line in problems:
            print(" -", line)
        sys.exit(1)
    print("OK: every image went through the blur step. (Still eyeball a sample - see docs/POPIA.md.)")


if __name__ == "__main__":
    main()
