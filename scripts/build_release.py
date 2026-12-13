"""Step 7b: build the release folder, check it, and (only if YOU ask) upload it to Hugging Face.

Build + check only (safe, uploads nothing):
    python scripts\\build_release.py --repo-id YOUR_HF_NAME/road-scene-za --takedown-email you@example.com ^
        --author "Your Name" --collection "Vaal Triangle, Dec 2026" --camera "Phone model, 1080p 30fps"
Upload (private repo, your own token in the HF_TOKEN environment variable):
    python scripts\\build_release.py ...same options... --upload --i-checked-samples
"""

import argparse
import datetime
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from roadscene.release import LICENSES, assemble_release, release_problems, upload  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yolo", type=Path, default=Path("data/yolo"), help="output of convert_labelstudio.py")
    p.add_argument("--blurred", type=Path, default=Path("data/blurred"), help="output of blur_frames.py")
    p.add_argument("--originals", type=Path, default=Path("data/frames"),
                   help="un-blurred frames (leak check)")
    p.add_argument("--out", type=Path, default=Path("release"))
    p.add_argument("--repo-id", required=True, help="e.g. yourname/road-scene-za")
    p.add_argument("--name", default="Road Scenes South Africa")
    p.add_argument("--license", choices=sorted(LICENSES), default="cc-by-4.0")
    p.add_argument("--author", required=True)
    p.add_argument("--takedown-email", required=True)
    p.add_argument("--takedown-days", default="5")
    p.add_argument("--collection", required=True, help="where and when you filmed (written into the card)")
    p.add_argument("--camera", required=True)
    p.add_argument("--annotators", default="the dataset author (single annotator)")
    p.add_argument("--region-note", default=" (the Vaal Triangle area, Gauteng/Free State)")
    p.add_argument("--blur-note", default="")
    p.add_argument("--repo-url", default="https://github.com/thatoSM/road-scene-detector")
    p.add_argument("--seed", type=int, default=0, help="the seed you used in split_dataset.py")
    p.add_argument("--allow-no-plates", action="store_true")
    p.add_argument("--upload", action="store_true", help="really upload (default: do nothing online)")
    p.add_argument("--i-checked-samples", action="store_true",
                   help="you looked at 50+ blurred images yourself (docs/POPIA.md)")
    p.add_argument("--public", action="store_true", help="make the repo public (default private)")
    args = p.parse_args()

    year = str(datetime.date.today().year)
    values = {
        "license": args.license, "name": args.name, "author": args.author, "year": year,
        "takedown": args.takedown_email, "takedown_days": args.takedown_days,
        "collection": args.collection, "camera": args.camera, "annotators": args.annotators,
        "region_note": args.region_note, "blur_note": args.blur_note, "repo_url": args.repo_url,
        "repo_id": args.repo_id, "cite_key": "roadscenesa" + year,
        "guide_url": f"{args.repo_url}/blob/main/docs/LABELLING_GUIDE.md",
    }
    result = assemble_release(args.yolo, args.blurred, args.out, values, args.seed)
    problems = release_problems(args.out, args.originals if args.originals.exists() else None,
                                args.allow_no_plates)
    for w in result["warnings"]:
        print("WARNING:", w)
    if problems:
        print("RELEASE BLOCKED:")
        for line in problems:
            print(" -", line)
        sys.exit(1)
    print(f"Release folder ready and checked: {args.out} ({len(result['rows'])} images)")

    if not args.upload:
        print("Nothing was uploaded. Read release\\README.md, check samples, then re-run with "
              "--upload --i-checked-samples")
        return
    if not args.i_checked_samples:
        sys.exit("Refusing to upload: add --i-checked-samples once you have looked at 50+ blurred images.")
    token = os.environ.get("HF_TOKEN")  # None -> huggingface_hub uses your cached `huggingface-cli login`
    url = upload(args.out, args.repo_id, private=not args.public, token=token)
    print(f"Uploaded: {url} ({'public' if args.public else 'private'})")


if __name__ == "__main__":
    main()
