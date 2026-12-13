import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from roadscene.classes import CLASSES
from roadscene.labelstudio import convert, image_name, to_yolo_line, video_of

ROOT = Path(__file__).resolve().parent.parent


def box(label, x, y, w, h, ow=1000, oh=500, rotation=0):
    return {"type": "rectanglelabels", "original_width": ow, "original_height": oh,
            "value": {"x": x, "y": y, "width": w, "height": h, "rotation": rotation,
                      "rectanglelabels": [label]}}


def test_config_xml_labels_match_classes_in_order():
    tree = ET.parse(ROOT / "labelstudio" / "config.xml")
    labels = [e.get("value") for e in tree.iter("Label")]
    assert labels == CLASSES


def test_box_math_percent_topleft_to_yolo_center():
    line, status = to_yolo_line(box("bakkie", 10, 20, 20, 40), CLASSES)
    assert status == "ok"
    cls, cx, cy, w, h = line.split()
    assert cls == "1"
    assert (float(cx), float(cy), float(w), float(h)) == pytest.approx((0.2, 0.4, 0.2, 0.4))


def test_box_is_clipped_to_image_and_tiny_boxes_dropped():
    line, _ = to_yolo_line(box("taxi", 90, 90, 30, 30), CLASSES)
    assert [float(v) for v in line.split()[1:]] == pytest.approx([0.95, 0.95, 0.1, 0.1])
    assert to_yolo_line(box("taxi", 10, 10, 0.1, 0.1), CLASSES)[0] is None


def test_unknown_label_raises():
    with pytest.raises(ValueError):
        to_yolo_line(box("scooter", 1, 1, 10, 10), CLASSES)


def test_image_name_handles_local_files_and_uploads():
    local = {"data": {"image": "/data/local-files/?d=frames/vid_a/vid_a_00000333.jpg"}}
    upload = {"data": {"image": "/data/upload/3/ab12cd34-vid_a_00000333.jpg"}}
    assert image_name(local) == "vid_a_00000333.jpg"
    assert image_name(upload) == "ab12cd34-vid_a_00000333.jpg"
    assert video_of("vid_a_00000333.jpg") == "vid_a"


def make_frames(tmp_path):
    for vid in ("vid_a", "vid_b"):
        d = tmp_path / "frames" / vid
        d.mkdir(parents=True)
        for ms in (0, 500):
            cv2.imwrite(str(d / f"{vid}_{ms:08d}.jpg"), np.zeros((50, 100, 3), np.uint8))
    (tmp_path / "splits.json").write_text(json.dumps({"train": ["vid_a"], "val": ["vid_b"]}))


def task(path, results, cancelled=False, no_annotation=False):
    t = {"data": {"image": f"/data/local-files/?d=frames/{path}"}, "annotations": []}
    if not no_annotation:
        t["annotations"].append({"was_cancelled": cancelled, "result": results})
    return t


def test_convert_end_to_end(tmp_path):
    make_frames(tmp_path)
    export = [
        task("vid_a/vid_a_00000000.jpg",
             [box("taxi", 0, 0, 50, 50), box("pothole", 60, 60, 10, 10)]),
        task("vid_a/vid_a_00000500.jpg", []),                      # background image
        task("vid_b/vid_b_00000000.jpg", [box("robot", 10, 10, 10, 10)]),
        task("vid_b/vid_b_00000500.jpg", [box("taxi", 0, 0, 5, 5)], cancelled=True),
        task("vid_b/nope.jpg", [], no_annotation=True),
        task("vid_b/ghost_00000000.jpg", [box("taxi", 0, 0, 5, 5)]),  # file not on disk
    ]
    (tmp_path / "export.json").write_text(json.dumps(export))
    out = tmp_path / "yolo"
    s = convert(tmp_path / "export.json", tmp_path / "frames", tmp_path / "splits.json", out)

    assert (s.images, s.boxes, s.background_images) == (3, 3, 1)
    assert s.skipped_unlabelled == 2          # cancelled + never annotated
    assert s.skipped_missing_file == ["ghost_00000000.jpg"]
    assert s.per_class["taxi"] == 1 and s.per_class["robot"] == 1
    assert (out / "images/train/vid_a_00000000.jpg").exists()
    assert (out / "images/val/vid_b_00000000.jpg").exists()
    lines = (out / "labels/train/vid_a_00000000.txt").read_text().splitlines()
    assert lines[0].split()[0] == "0" and lines[1].split()[0] == "3"
    assert (out / "labels/train/vid_a_00000500.txt").read_text() == ""
    cfg = yaml.safe_load((out / "dataset.yaml").read_text())
    assert cfg["names"][5] == "donkey_cart" and cfg["val"] == "images/val"


def test_video_missing_from_splits_is_reported(tmp_path):
    make_frames(tmp_path)
    (tmp_path / "splits.json").write_text(json.dumps({"train": ["vid_a"], "val": []}))
    (tmp_path / "e.json").write_text(
        json.dumps([task("vid_b/vid_b_00000000.jpg", [box("taxi", 0, 0, 20, 20)])]))
    s = convert(tmp_path / "e.json", tmp_path / "frames", tmp_path / "splits.json", tmp_path / "o")
    assert s.images == 0 and s.skipped_not_in_split == ["vid_b_00000000.jpg"]
