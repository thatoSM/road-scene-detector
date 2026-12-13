import cv2
import numpy as np
import pytest

from roadscene.classes import CLASSES
from roadscene.dataset_split import (
    build_manifest,
    check_manifest,
    split_three_way,
    summarize,
    write_manifest,
)

VIDEOS = [f"vid{i}" for i in range(10)]


def test_split_is_deterministic_and_disjoint():
    a = split_three_way(VIDEOS, seed=3)
    assert a == split_three_way(list(reversed(VIDEOS)), seed=3)  # input order must not matter
    assert a != split_three_way(VIDEOS, seed=4)
    got = a["train"] + a["val"] + a["test"]
    assert sorted(got) == sorted(VIDEOS) and len(set(got)) == len(got)
    assert (len(a["train"]), len(a["val"]), len(a["test"])) == (7, 2, 1) or all(a.values())


def test_every_split_gets_a_video_even_when_tiny():
    s = split_three_way(["a", "b", "c"])
    assert all(len(v) == 1 for v in s.values())
    with pytest.raises(ValueError):
        split_three_way(["a", "b"])
    with pytest.raises(ValueError):
        split_three_way(VIDEOS, ratios=(0.5, 0.5, 0.5))


def make_yolo(tmp_path, layout):
    """layout: list of (split, image name, [class names])."""
    rng = np.random.default_rng(0)
    for i, (split, name, classes) in enumerate(layout):
        (tmp_path / "images" / split).mkdir(parents=True, exist_ok=True)
        (tmp_path / "labels" / split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp_path / "images" / split / name), rng.integers(0, 255, (16, 16, 3), np.uint8) + i)
        lines = [f"{CLASSES.index(c)} 0.5 0.5 0.1 0.1" for c in classes]
        (tmp_path / "labels" / split / (name[:-4] + ".txt")).write_text("\n".join(lines))
    return tmp_path


ALL = list(CLASSES) * 20  # 20 boxes of every class


def good_layout():
    return [("train", "a_1.jpg", ALL), ("val", "b_1.jpg", ALL), ("test", "c_1.jpg", ALL)]


def test_clean_manifest_has_no_errors(tmp_path):
    rows = build_manifest(make_yolo(tmp_path, good_layout()))
    assert check_manifest(rows) == ([], [])
    s = summarize(rows)
    assert s["val"]["classes"]["taxi"] == 20 and s["test"]["videos"] == 1
    write_manifest(rows, tmp_path / "manifest.csv")
    assert (tmp_path / "manifest.csv").read_text().startswith("image,video,split,boxes,taxi")


def test_leak_same_video_in_two_splits(tmp_path):
    layout = good_layout() + [("test", "a_2.jpg", ["taxi"])]
    errors, _ = check_manifest(build_manifest(make_yolo(tmp_path, layout)))
    assert any("LEAK: video 'a'" in e for e in errors)


def test_leak_identical_file_in_two_splits(tmp_path):
    root = make_yolo(tmp_path, good_layout())
    (root / "images" / "test" / "c_1.jpg").write_bytes((root / "images" / "val" / "b_1.jpg").read_bytes())
    errors, _ = check_manifest(build_manifest(root))
    assert any("identical image files" in e for e in errors)


def test_empty_class_in_test_is_error_in_train_is_warning(tmp_path):
    no_donkey = [c for c in ALL if c != "donkey_cart"]
    layout = [("train", "a_1.jpg", no_donkey), ("val", "b_1.jpg", ALL), ("test", "c_1.jpg", no_donkey)]
    errors, warnings = check_manifest(build_manifest(make_yolo(tmp_path, layout)))
    assert errors == ["class 'donkey_cart' has 0 boxes in test"]
    assert warnings == ["class 'donkey_cart' has 0 boxes in train"]


def test_missing_split_is_an_error(tmp_path):
    errors, _ = check_manifest(build_manifest(make_yolo(tmp_path, good_layout()[:2])))
    assert "split 'test' has no images" in errors
