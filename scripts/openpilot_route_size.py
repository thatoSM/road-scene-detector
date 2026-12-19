"""Lesson step: check how big a public openpilot route is BEFORE downloading anything.

    python scripts\\openpilot_route_size.py "a2a0ccea32023010|2023-07-27--13-01-19" --segments 0:3
    python scripts\\openpilot_route_size.py "<route>" --segments 0:3 --download     # only if under the cap

Only the SMALL files are considered: qlog.bz2 (decimated logs) and qcamera.ts (low-res video).
Everything lands in data\\openpilot\\ (one folder: delete it to get the space back).
If the total is over --cap-mb (default 500) or unknown, nothing is downloaded: ask yourself first.
"""

import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roadscene.openpilot_study import (  # noqa: E402
    DEFAULT_CAP_MB,
    DOWNLOAD_DIR,
    SMALL_KINDS,
    check_budget,
    files_api_url,
    head_size,
    parse_route,
    pick_files,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("route", help='route name, quote it in PowerShell: "dongle|2023-07-27--13-01-19"')
    p.add_argument("--segments", default=None, help="which minutes: 0:3, 2, -1 ... (default: all)")
    p.add_argument("--cap-mb", type=float, default=DEFAULT_CAP_MB)
    p.add_argument("--download", action="store_true", help="actually download (only if under the cap)")
    p.add_argument("--out", type=Path, default=DOWNLOAD_DIR)
    args = p.parse_args()

    import json

    dongle, stamp, sel = parse_route(args.route)
    selector = args.segments or sel
    url = files_api_url(args.route)
    print(f"Asking {url}")
    try:
        with urllib.request.urlopen(url, timeout=30) as r:  # noqa: S310
            listing = json.load(r)
    except Exception as e:  # noqa: BLE001 - beginner-friendly message instead of a traceback
        sys.exit(f"Could not read the file list ({e}). See docs/OPENPILOT_LESSON.md, step 3.")

    files = pick_files(listing, SMALL_KINDS, selector)
    if not files:
        sys.exit("No qlog/qcamera files for those segments (private route, or wrong segments?).")

    sizes, unknown = [], 0
    for seg, kind, furl in files:
        try:
            size = head_size(furl)
        except Exception:  # noqa: BLE001
            size = None
        if size is None:
            unknown += 1
        else:
            sizes.append(size)
        print(f"  segment {seg:>3} {kind:<9} {'?' if size is None else f'{size / 1e6:8.1f} MB'}")

    ok, mb = check_budget(sizes, args.cap_mb)
    print(f"\nTotal: {mb:.1f} MB, {len(files)} files ({unknown} of unknown size). Cap: {args.cap_mb:.0f} MB.")
    if unknown or not ok:
        print("NOT downloading: size is over the cap or unknown. Pick fewer segments, or decide yourself.")
        sys.exit(2)
    if not args.download:
        print("Under the cap. Add --download to fetch it into", args.out)
        return

    folder = args.out / f"{dongle}_{stamp}"
    folder.mkdir(parents=True, exist_ok=True)
    for seg, kind, furl in files:
        ext = ".bz2" if kind == "qlogs" else ".ts"
        dest = folder / f"{seg}_{kind[:-1]}{ext}"
        if not dest.exists():
            urllib.request.urlretrieve(furl, dest)  # noqa: S310
        print("saved", dest)
    print(f"\nDone. Everything is in {folder.parent} - delete that folder to free the space.")


if __name__ == "__main__":
    main()
