"""Assemble a release folder (blurred images + labels + manifest + dataset card) and optionally upload it."""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import yaml

from roadscene.classes import CLASSES
from roadscene.dataset_split import (
    SPLITS,
    build_manifest,
    check_manifest,
    summarize,
    summary_markdown,
    write_manifest,
)
from roadscene.privacy import IMAGE_EXTS
from roadscene.release_check import verify_release

TEMPLATE = Path(__file__).resolve().parent.parent / "docs" / "dataset_card_template.md"

LICENSES = {
    "cc-by-4.0": ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/",
                  "Anyone may use, share and adapt the data, including commercially, if they credit you."),
    "cc-by-nc-4.0": ("CC BY-NC 4.0", "https://creativecommons.org/licenses/by-nc/4.0/",
                     "Free for non-commercial use with credit. Commercial use needs your permission."),
    "cc-by-sa-4.0": ("CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/",
                     "Like CC BY, but derived datasets must use the same licence."),
    "cc0-1.0": ("CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/",
                "No rights reserved; no credit required."),
}


def size_category(n: int) -> str:
    for limit, name in ((1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K")):
        if n < limit:
            return name
    return "100K<n<1M"


def fill(template: str, values: dict[str, str]) -> str:
    """Replace {{key}} markers. Unknown markers are left in place so they are caught as TODOs."""
    for k, v in values.items():
        template = template.replace("{{" + k + "}}", str(v))
    return template


def leftover_todos(card: str) -> list[str]:
    return sorted(set(re.findall(r"\{\{\w+\}\}|TODO[^\n]*", card)))


def assemble_release(
    yolo_dir: Path,
    blurred_dir: Path,
    out_dir: Path,
    card_values: dict[str, str],
    seed: int = 0,
) -> dict:
    """Copy blurred images (NOT the originals) + labels into out_dir and write manifest, yaml and card."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty; delete it first so no stale files get published")
    blurred = {p.name: p for p in blurred_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS}
    missing = []
    for split in SPLITS:
        img_dir = yolo_dir / "images" / split
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            src = blurred.get(img.name)
            if src is None:
                missing.append(img.name)
                continue
            (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out_dir / "images" / split / img.name)
            lbl = yolo_dir / "labels" / split / f"{img.stem}.txt"
            shutil.copy2(lbl, out_dir / "labels" / split / lbl.name)
    if missing:
        raise FileNotFoundError(f"{len(missing)} images have no blurred copy, e.g. {missing[:3]}")

    shutil.copy2(blurred_dir / "_privacy.json", out_dir / "_privacy.json")
    # Only keep privacy records for images that are really in the release.
    priv = json.loads((out_dir / "_privacy.json").read_text())
    in_release = {p.name for p in (out_dir / "images").rglob("*") if p.is_file()}
    priv["images"] = {k: v for k, v in priv["images"].items() if k in in_release}
    (out_dir / "_privacy.json").write_text(json.dumps(priv, indent=2))

    rows = build_manifest(out_dir)
    write_manifest(rows, out_dir / "manifest.csv")
    summary = summarize(rows)
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "dataset.yaml").write_text(yaml.safe_dump({
        "path": ".", "train": "images/train", "val": "images/val", "test": "images/test",
        "names": dict(enumerate(CLASSES)),
    }, sort_keys=False))

    lic = LICENSES[card_values["license"]]
    values = {
        **card_values, "seed": seed, "summary_table": summary_markdown(summary),
        "size_category": size_category(len(rows)),
        "license_name": lic[0], "license_url": lic[1], "license_note": lic[2],
    }
    card = fill(TEMPLATE.read_text(), values)
    (out_dir / "README.md").write_text(card)
    (out_dir / "LICENSE.txt").write_text(f"{lic[0]}\n{lic[1]}\nCopyright (c) {card_values['year']} "
                                         f"{card_values['author']}\n")
    errors, warnings = check_manifest(rows)
    return {"rows": rows, "errors": errors, "warnings": warnings, "todos": leftover_todos(card)}


def release_problems(release: Path, originals: Path | None, allow_no_plates: bool = False) -> list[str]:
    """Everything that must be fixed before upload: privacy gate + split checks + card TODOs."""
    problems = verify_release(release, originals, allow_no_plates)
    with (release / "manifest.csv").open() as f:
        rows = [{**r, **{k: int(r[k]) for k in ["boxes", *CLASSES]}} for r in csv.DictReader(f)]
    problems += check_manifest(rows)[0]
    problems += [f"dataset card still has: {t}" for t in leftover_todos((release / "README.md").read_text())]
    return problems


def upload(release: Path, repo_id: str, private: bool = True, token: str | None = None,
           api_factory: Callable | None = None) -> str:
    """Upload with huggingface_hub. The token comes from the caller (env var or cached login), never asked for."""
    if api_factory is None:
        from huggingface_hub import HfApi  # imported late: only needed when you actually upload
        api_factory = HfApi
    api = api_factory(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(release), repo_id=repo_id, repo_type="dataset",
                      commit_message="Add road-scene dataset release")
    return f"https://huggingface.co/datasets/{repo_id}"
