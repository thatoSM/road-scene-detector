"""The gate before publishing: fail loudly if anything in the release folder skipped the blur step."""

from __future__ import annotations

import json
from pathlib import Path

from roadscene.privacy import IMAGE_EXTS, sha256_file

# Anything else (videos, raw exports, notes) must not sneak into a public release.
ALLOWED_EXTS = IMAGE_EXTS | {".txt", ".csv", ".md", ".yaml", ".yml", ".json"}


def has_exif(path: Path) -> bool:
    """True if a JPEG still carries an EXIF block (where GPS location lives)."""
    if path.suffix.lower() not in {".jpg", ".jpeg"}:
        return False
    return b"Exif\x00\x00" in path.read_bytes()[:65536]


def verify_release(
    release: Path, originals: Path | None = None, allow_no_plates: bool = False
) -> list[str]:
    """Return a list of problems. Empty list = safe to publish (as far as this check can tell)."""
    manifest_path = release / "_privacy.json"
    if not manifest_path.exists():
        return [f"{manifest_path} is missing: the images never went through blur_frames.py"]
    problems: list[str] = []
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("dry_run"):
        problems.append("_privacy.json comes from a --dry-run: no images were blurred")
    kinds = manifest.get("kinds_checked", [])
    if "face" not in kinds:
        problems.append("face detection was not run")
    if "plate" not in kinds and not allow_no_plates:
        problems.append("number-plate detection was not run (--allow-no-plates only if you accept the risk)")

    known = manifest.get("images", {})
    original_hashes: dict[str, str] = {}
    if originals is not None:
        original_hashes = {
            sha256_file(p): p.name for p in originals.rglob("*") if p.suffix.lower() in IMAGE_EXTS
        }

    for p in sorted(release.rglob("*")):
        if not p.is_file() or p.name == "_privacy.json":
            continue
        rel = p.relative_to(release)
        if p.suffix.lower() not in ALLOWED_EXTS:
            problems.append(f"{rel}: file type not allowed in a release")
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        entry = known.get(p.name)
        if entry is None or "sha256" not in entry:
            problems.append(f"{rel}: not in the privacy manifest (never blurred?)")
            continue
        digest = sha256_file(p)
        if digest != entry["sha256"]:
            problems.append(f"{rel}: changed since it was blurred (hash mismatch)")
        if digest in original_hashes:
            problems.append(f"{rel}: byte-identical to original {original_hashes[digest]} (UNBLURRED)")
        if has_exif(p):
            problems.append(f"{rel}: still has EXIF metadata (could contain GPS)")
    return problems
