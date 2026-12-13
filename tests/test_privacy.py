import json
import shutil

import cv2
import numpy as np
import pytest

from roadscene.privacy import (
    Detection,
    blur_image,
    decode_yolo_output,
    pad_box,
    process_folder,
)
from roadscene.release_check import verify_release


class FakeDetector:
    """Always 'finds' one thing at a fixed place, so tests need no model files."""

    def __init__(self, kind="face", score=0.9, box=(40, 40, 30, 30)):
        self.kind, self.score, self.box = kind, score, box

    def detect(self, img):
        return [Detection(*self.box, self.score, self.kind)]


def noisy(h=120, w=160, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_blur_changes_only_the_box_area():
    img = noisy()
    out, dets = blur_image(img, [FakeDetector()], pad=0.0)
    assert len(dets) == 1
    assert np.array_equal(out[:, :30], img[:, :30])            # outside untouched
    assert not np.array_equal(out[40:70, 40:70], img[40:70, 40:70])
    assert out[40:70, 40:70].std() < img[40:70, 40:70].std() / 3  # detail is really gone


def test_input_image_is_not_modified():
    img = noisy()
    before = img.copy()
    blur_image(img, [FakeDetector()])
    assert np.array_equal(img, before)


def test_pad_box_clips_to_image():
    d = Detection(0, 0, 50, 50, 0.9, "face")
    assert pad_box(d, (100, 100, 3), 0.5) == (0, 0, 75, 75)
    assert pad_box(Detection(90, 90, 50, 50, 0.9, "face"), (100, 100, 3), 0.5)[2:] == (100, 100)


def test_decode_channels_first_and_end_to_end():
    # one detection: centre (320, 320), 100x50, score 0.8, in a 640 letterbox with no padding
    cf = np.zeros((1, 5, 10), np.float32)
    cf[0, :, 0] = [320, 320, 100, 50, 0.8]
    (x1, y1, x2, y2, s), = decode_yolo_output(cf, ratio=0.5, pad=(0, 0), conf=0.25)
    assert (x1, y1, x2, y2) == (540.0, 590.0, 740.0, 690.0) and s == pytest.approx(0.8)
    e2e = np.zeros((1, 300, 6), np.float32)
    e2e[0, 0] = [10, 20, 110, 70, 0.6, 0]
    (box,) = decode_yolo_output(e2e, ratio=1.0, pad=(10, 20), conf=0.25)
    assert box[:4] == (0.0, 0.0, 100.0, 50.0)
    assert decode_yolo_output(e2e, 1.0, (0, 0), conf=0.9) == []


def make_release(tmp_path, kinds=("face", "plate")):
    frames, blurred, release = tmp_path / "frames", tmp_path / "blurred", tmp_path / "release"
    (frames / "vid1").mkdir(parents=True)
    cv2.imwrite(str(frames / "vid1" / "vid1_00000100.jpg"), noisy())
    dets = [FakeDetector(k) for k in kinds]
    process_folder(frames, blurred, dets)
    shutil.copytree(blurred, release)
    return frames, release


def test_process_folder_writes_manifest_and_report(tmp_path):
    frames, release = make_release(tmp_path)
    m = json.loads((release / "_privacy.json").read_text())
    assert m["totals"]["faces"] == 1 and m["totals"]["plates"] == 1
    assert "sha256" in m["images"]["vid1_00000100.jpg"]


def test_dry_run_writes_no_images(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    cv2.imwrite(str(frames / "a_1.jpg"), noisy())
    rep = process_folder(frames, None, [FakeDetector()])
    assert rep["dry_run"] and not (tmp_path / "blurred").exists()


def test_low_confidence_is_flagged_for_review_but_still_blurred(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    cv2.imwrite(str(frames / "a_1.jpg"), noisy())
    rep = process_folder(frames, tmp_path / "b", [FakeDetector(score=0.35)])
    assert rep["totals"]["needs_review"] == 1 and rep["totals"]["faces"] == 1


def test_verify_passes_for_proper_release(tmp_path):
    frames, release = make_release(tmp_path)
    assert verify_release(release, frames) == []


def test_verify_fails_when_original_is_copied_in(tmp_path):
    frames, release = make_release(tmp_path)
    original = next(frames.rglob("*.jpg"))
    shutil.copy(original, release / "vid1_00000100.jpg")  # overwrite with the unblurred one
    problems = verify_release(release, frames)
    assert any("UNBLURRED" in p for p in problems)


def test_verify_fails_on_unknown_image_missing_manifest_video_and_dry_run(tmp_path):
    frames, release = make_release(tmp_path)
    cv2.imwrite(str(release / "sneaky.jpg"), noisy(seed=5))
    (release / "clip.mp4").write_bytes(b"x")
    problems = " | ".join(verify_release(release, frames))
    assert "sneaky.jpg: not in the privacy manifest" in problems
    assert "clip.mp4: file type not allowed" in problems
    assert "missing" in verify_release(tmp_path / "frames")[0]


def test_verify_fails_without_plate_detection_unless_allowed(tmp_path):
    frames, release = make_release(tmp_path, kinds=("face",))
    assert any("plate" in p for p in verify_release(release, frames))
    assert verify_release(release, frames, allow_no_plates=True) == []


def test_verify_detects_exif_and_tampering(tmp_path):
    frames, release = make_release(tmp_path)
    target = next(release.rglob("*.jpg"))
    data = target.read_bytes()
    target.write_bytes(data[:2] + b"\xff\xe1\x00\x08Exif\x00\x00" + data[2:])  # fake EXIF block
    problems = " | ".join(verify_release(release, frames))
    assert "EXIF" in problems and "hash mismatch" in problems
