import json

import cv2
import numpy as np
import pytest

from roadscene.classes import CLASSES
from roadscene.privacy import Detection, process_folder
from roadscene.release import (
    assemble_release,
    fill,
    leftover_todos,
    release_problems,
    size_category,
    upload,
)

CARD = {
    "license": "cc-by-4.0", "name": "Test Set", "author": "A. Person", "year": "2026",
    "takedown": "me@example.org", "takedown_days": "5", "collection": "Somewhere, Dec 2026",
    "camera": "Phone", "annotators": "me", "region_note": "", "blur_note": "", "repo_url": "https://x/y",
    "repo_id": "me/test", "cite_key": "test2026", "guide_url": "https://x/y/guide",
}


class Face:
    kind = "face"

    def detect(self, img):
        return [Detection(2, 2, 6, 6, 0.9, "face")]


class Plate(Face):
    kind = "plate"


def build_world(tmp_path):
    """frames + yolo labels for 3 videos in 3 splits, blurred copies made by the real blur code."""
    rng = np.random.default_rng(1)
    yolo, frames = tmp_path / "yolo", tmp_path / "frames"
    for i, split in enumerate(["train", "val", "test"]):
        name = f"v{i}_00000100.jpg"
        img = rng.integers(0, 255, (32, 32, 3), np.uint8)
        (frames / f"v{i}").mkdir(parents=True)
        cv2.imwrite(str(frames / f"v{i}" / name), img)
        (yolo / "images" / split).mkdir(parents=True)
        (yolo / "labels" / split).mkdir(parents=True)
        cv2.imwrite(str(yolo / "images" / split / name), img)
        lines = [f"{k} 0.5 0.5 0.2 0.2" for k in range(len(CLASSES))] * 20
        (yolo / "labels" / split / f"v{i}_00000100.txt").write_text("\n".join(lines))
    process_folder(frames, tmp_path / "blurred", [Face(), Plate()])
    return yolo, frames, tmp_path / "blurred"


def test_assemble_creates_card_manifest_and_passes_checks(tmp_path):
    yolo, frames, blurred = build_world(tmp_path)
    out = tmp_path / "release"
    result = assemble_release(yolo, blurred, out, CARD, seed=7)
    assert result["errors"] == [] and result["todos"] == []
    card = (out / "README.md").read_text()
    assert card.startswith("---\nlicense: cc-by-4.0") and "seed 7" in card and "me@example.org" in card
    assert "| test | 1 | 1 |" in card
    assert release_problems(out, frames) == []
    for f in ["manifest.csv", "dataset.yaml", "LICENSE.txt", "_privacy.json", "split_summary.json"]:
        assert (out / f).exists()


def test_release_contains_blurred_not_original_pixels(tmp_path):
    yolo, frames, blurred = build_world(tmp_path)
    out = tmp_path / "release"
    assemble_release(yolo, blurred, out, CARD)
    orig = cv2.imread(str(yolo / "images" / "train" / "v0_00000100.jpg"))
    rel = cv2.imread(str(out / "images" / "train" / "v0_00000100.jpg"))
    assert not np.array_equal(orig[2:8, 2:8], rel[2:8, 2:8])


def test_unblurred_image_in_release_is_caught(tmp_path):
    yolo, frames, blurred = build_world(tmp_path)
    out = tmp_path / "release"
    assemble_release(yolo, blurred, out, CARD)
    (out / "images" / "train" / "v0_00000100.jpg").write_bytes(
        next((frames / "v0").glob("*.jpg")).read_bytes())
    assert any("UNBLURRED" in p for p in release_problems(out, frames))


def test_missing_blurred_copy_and_nonempty_out_dir(tmp_path):
    yolo, frames, blurred = build_world(tmp_path)
    next(blurred.rglob("v1_*.jpg")).unlink()
    with pytest.raises(FileNotFoundError):
        assemble_release(yolo, blurred, tmp_path / "r1", CARD)
    (tmp_path / "r2").mkdir()
    (tmp_path / "r2" / "old.jpg").write_bytes(b"x")
    with pytest.raises(FileExistsError):
        assemble_release(yolo, blurred, tmp_path / "r2", CARD)


def test_unfilled_placeholder_blocks_release(tmp_path):
    yolo, frames, blurred = build_world(tmp_path)
    values = {**CARD, "camera": "TODO fill in"}
    out = tmp_path / "release"
    assemble_release(yolo, blurred, out, values)
    assert any("TODO" in p for p in release_problems(out, frames))
    assert leftover_todos(fill("a {{x}} b", {})) == ["{{x}}"]


def test_size_category():
    assert size_category(999) == "n<1K" and size_category(1000) == "1K<n<10K"


def test_upload_uses_given_api_and_private_by_default(tmp_path):
    calls = []

    class FakeApi:
        def __init__(self, token=None):
            calls.append(("init", token))

        def create_repo(self, repo_id, **kw):
            calls.append(("create", repo_id, kw["private"], kw["repo_type"]))

        def upload_folder(self, **kw):
            calls.append(("upload", kw["repo_id"], kw["folder_path"]))

    url = upload(tmp_path, "me/test", token="t", api_factory=FakeApi)
    assert url == "https://huggingface.co/datasets/me/test"
    assert calls[1] == ("create", "me/test", True, "dataset") and calls[0] == ("init", "t")


def test_cli_never_uploads_without_flags(tmp_path, monkeypatch):
    # The script must not even import huggingface_hub unless --upload is given.
    import sys
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    yolo, frames, blurred = build_world(tmp_path)
    import subprocess
    cmd = [sys.executable, "scripts/build_release.py", "--yolo", str(yolo), "--blurred", str(blurred),
           "--originals", str(frames), "--out", str(tmp_path / "rel"), "--repo-id", "me/t",
           "--author", "A", "--takedown-email", "a@b.c", "--collection", "x", "--camera", "y"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Nothing was uploaded" in r.stdout
    r = subprocess.run([*cmd, "--out", str(tmp_path / "rel2"), "--upload"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "--i-checked-samples" in (r.stdout + r.stderr)
    assert json.loads((tmp_path / "rel" / "_privacy.json").read_text())["kinds_checked"]
