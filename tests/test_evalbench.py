import json

import cv2
import numpy as np
import pytest

from roadscene.classes import CLASSES
from roadscene.evalbench import (
    SCHEMA,
    average_precision,
    decode_detections,
    evaluate,
    iou_matrix,
    leaderboard_markdown,
    load_results,
    load_split,
    nms,
    result_markdown,
    run_benchmark,
)

W = H = 100


def make_dataset(tmp_path, n=4):
    """n test images, each with a taxi at a fixed place and (even images) a pedestrian."""
    img_dir, lbl_dir = tmp_path / "images" / "test", tmp_path / "labels" / "test"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for i in range(n):
        cv2.imwrite(str(img_dir / f"v{i}_1.jpg"), np.full((H, W, 3), 50 + i, np.uint8))
        lines = ["0 0.3 0.3 0.2 0.2"]            # taxi: x 20-40, y 20-40
        if i % 2 == 0:
            lines.append("2 0.7 0.7 0.2 0.2")    # pedestrian: x 60-80, y 60-80
        (lbl_dir / f"v{i}_1.txt").write_text("\n".join(lines))
    return tmp_path


class Oracle:
    """Predicts the ground truth exactly (looks the answer up by image brightness)."""

    provider = "oracle"

    def __init__(self, shift=0.0, skip_class=None, extra_fp=False):
        self.shift, self.skip, self.fp = shift, skip_class, extra_fp

    def __call__(self, img):
        i = int(img[0, 0, 0]) - 50
        out = [[20 + self.shift, 20 + self.shift, 40 + self.shift, 40 + self.shift, 0.9, 0]]
        if i % 2 == 0:
            out.append([60 + self.shift, 60 + self.shift, 80 + self.shift, 80 + self.shift, 0.8, 2])
        if self.fp:
            out.append([0, 80, 10, 90, 0.95, 0])  # confident false alarm
        out = [o for o in out if o[5] != self.skip]
        return np.array(out, dtype=float).reshape(-1, 6)


def test_iou_and_ap_basics():
    a = np.array([[0, 0, 10, 10]], float)
    assert iou_matrix(a, a)[0, 0] == pytest.approx(1.0)
    assert iou_matrix(a, np.array([[5, 0, 15, 10]], float))[0, 0] == pytest.approx(1 / 3)
    assert iou_matrix(a, np.zeros((0, 4))).shape == (1, 0)
    assert average_precision(np.array([1.0]), np.array([1.0])) == pytest.approx(1.0)


def test_load_split_converts_to_pixels(tmp_path):
    data = load_split(make_dataset(tmp_path))
    assert len(data) == 4
    assert data[0][1][0].tolist() == [20.0, 20.0, 40.0, 40.0, 0.0]
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path, "nope")


def test_perfect_predictor_scores_one(tmp_path):
    res = run_benchmark(Oracle(), make_dataset(tmp_path), name="oracle")
    m = res["metrics"]
    assert res["schema"] == SCHEMA and res["dataset"] == {"split": "test", "images": 4, "boxes": 6}
    assert m["map50"] == pytest.approx(1.0) and m["map50_95"] == pytest.approx(1.0, abs=1e-6)
    assert m["precision"] == pytest.approx(1.0) and m["recall"] == pytest.approx(1.0)
    assert m["per_class"]["taxi"]["boxes"] == 4
    assert m["per_class"]["pothole"]["ap50"] is None   # class absent from the test set: n/a, not 0
    assert res["latency_ms"]["images_timed"] == 4 and res["latency_ms"]["p50"] >= 0


def test_shifted_boxes_keep_map50_but_lose_map50_95(tmp_path):
    m = run_benchmark(Oracle(shift=3), make_dataset(tmp_path))["metrics"]   # IoU about 0.54... still > 0.5
    assert m["map50"] == pytest.approx(1.0)
    assert m["map50_95"] < 0.6


def test_missing_class_gets_zero_ap_and_hurts_the_mean(tmp_path):
    m = run_benchmark(Oracle(skip_class=2), make_dataset(tmp_path))["metrics"]
    assert m["per_class"]["pedestrian"]["ap50"] == 0.0
    assert m["per_class"]["taxi"]["ap50"] == pytest.approx(1.0)
    assert m["map50"] == pytest.approx(0.5)


def test_false_positive_with_high_score_lowers_precision_and_ap(tmp_path):
    taxi = run_benchmark(Oracle(extra_fp=True), make_dataset(tmp_path))["metrics"]["per_class"]["taxi"]
    assert taxi["ap50"] < 1.0 and taxi["precision"] < 1.0 and taxi["recall"] == pytest.approx(1.0)


def test_duplicate_predictions_count_as_false_positives():
    gt = [np.array([[0, 0, 10, 10, 0]], float)]
    pred = [np.array([[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.8, 0]], float)]
    ap = evaluate(pred, gt, CLASSES)["per_class"]["taxi"]
    assert ap["recall"] == 1.0 and ap["precision"] == 1.0  # best-F1 point is after the first box
    assert ap["ap50"] == pytest.approx(1.0)  # the duplicate comes later: precision falls after full recall


def test_nms_and_decode_layouts():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), np.array([0, 0, 0]), 0.5)
    assert keep.tolist() == [0, 2]
    # channels-first (1, 4+nc, N): two overlapping taxi boxes + one pedestrian
    out = np.zeros((1, 4 + len(CLASSES), 20), np.float32)  # N must exceed 4+nc, as in real exports
    out[0, :4, 0] = [100, 100, 40, 40]
    out[0, 4, 0] = 0.9
    out[0, :4, 1] = [102, 100, 40, 40]
    out[0, 4, 1] = 0.5
    out[0, :4, 2] = [300, 300, 20, 20]
    out[0, 6, 2] = 0.6
    det = decode_detections(out, ratio=1.0, pad=(0, 0))
    assert len(det) == 2 and det[0].tolist() == [80, 80, 120, 120, pytest.approx(0.9), 0]
    assert det[1][5] == 2
    # end-to-end layout with letterbox padding removed
    e2e = np.zeros((1, 300, 6), np.float32)
    e2e[0, 0] = [20, 30, 120, 130, 0.7, 3]
    (d,) = decode_detections(e2e, ratio=0.5, pad=(10, 20))
    assert d.tolist() == [pytest.approx(20), pytest.approx(20), pytest.approx(220), pytest.approx(220),
                          pytest.approx(0.7), 3]
    assert decode_detections(np.zeros((1, 10, 5)), 1.0, (0, 0)).shape == (0, 6)


def test_markdown_json_and_leaderboard(tmp_path):
    data = make_dataset(tmp_path / "d")
    good = run_benchmark(Oracle(), data, name="good")
    bad = run_benchmark(Oracle(skip_class=2), data, name="bad")
    md = result_markdown(bad)
    assert "| pedestrian | 2 | 0.000 |" in md and "| pothole | 0 | n/a |" in md
    res = tmp_path / "results"
    res.mkdir()
    for r in (bad, good):
        (res / f"{r['model']['name']}.json").write_text(json.dumps(r))
    (res / "other.json").write_text(json.dumps({"hello": 1}))   # not a result file: ignored
    board = leaderboard_markdown(load_results(res)).splitlines()
    assert board[2].startswith("| 1 | good |") and board[3].startswith("| 2 | bad |")
