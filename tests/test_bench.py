import cv2
import numpy as np
import pytest

from roadscene.bench import letterbox, load_batch, results_table, summarize, time_backend


def test_letterbox_shape_range_and_padding():
    img = np.full((360, 640, 3), 255, np.uint8)   # wide image -> padded top/bottom
    out = letterbox(img, 640)
    assert out.shape == (1, 3, 640, 640) and out.dtype == np.float32
    assert out.max() <= 1.0 and out.min() >= 0.0
    assert out[0, 0, 0, 0] == pytest.approx(114 / 255)   # grey padding in the corner
    assert out[0, 0, 320, 320] == pytest.approx(1.0)     # white image in the middle


def test_letterbox_converts_bgr_to_rgb():
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, :, 0] = 255  # blue in BGR
    out = letterbox(img, 64)
    assert out[0, 2].min() == 1.0 and out[0, 0].max() == 0.0  # blue ends up in channel 2


def test_load_batch_samples_requested_count(tmp_path):
    for i in range(10):
        cv2.imwrite(str(tmp_path / f"{i}.jpg"), np.zeros((48, 64, 3), np.uint8))
    assert len(load_batch(tmp_path, 4, size=32)) == 4
    assert len(load_batch(tmp_path, 50, size=32)) == 10
    with pytest.raises(FileNotFoundError):
        load_batch(tmp_path / "nothing_here", 3)


def test_summarize_fps_math():
    t = summarize("x", [0.010] * 100)
    assert t.mean_ms == pytest.approx(10.0) and t.fps == pytest.approx(100.0)


def test_time_backend_runs_warmup_plus_iters_and_syncs():
    calls, syncs = [], []
    inputs = [np.zeros(1), np.ones(1)]
    t = time_backend("dummy", lambda x: calls.append(1), inputs, warmup=3, iters=5,
                     sync=lambda: syncs.append(1))
    assert len(calls) == 8
    assert len(syncs) == 1 + 5
    assert t.label == "dummy" and t.fps > 0


def test_results_table_speedup_relative_to_baseline():
    rows = [summarize("ORT", [0.02] * 5), summarize("TRT FP16", [0.01] * 5)]
    table = results_table(rows)
    assert "| ORT |" in table and "1.00x" in table and "2.00x" in table
