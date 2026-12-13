import cv2
import numpy as np
import pytest

from roadscene.frames import extract_video, find_videos, split_by_video

W, H = 320, 240


def make_video(path, n_sharp=30, n_blur=30, n_still=30, fps=30):
    """Synthetic clip: moving sharp noise, then blurry frames, then a frozen frame."""
    rng = np.random.default_rng(0)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    assert writer.isOpened()
    for _ in range(n_sharp):  # new random texture each frame = sharp and different
        writer.write(rng.integers(0, 256, (H, W, 3), dtype=np.uint8))
    for _ in range(n_blur):  # heavily blurred = low Laplacian variance
        img = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
        writer.write(cv2.GaussianBlur(img, (31, 31), 0))
    still = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    for _ in range(n_still):  # identical frames = near duplicates
        writer.write(still)
    writer.release()


def test_extract_skips_blurry_and_duplicates(tmp_path):
    vid = tmp_path / "clip_a.avi"
    make_video(vid)
    stats = extract_video(vid, tmp_path / "frames", every=5)
    assert stats.frames_read == 90
    assert stats.candidates == 18
    assert stats.skipped_blurry == 6          # every 5th of the 30 blurry frames
    assert stats.saved == 6 + 1               # 6 sharp + the first frozen frame
    assert stats.skipped_duplicate == 5       # rest of the frozen frame
    files = sorted((tmp_path / "frames" / "clip_a").glob("*.jpg"))
    assert len(files) == stats.saved


def test_filenames_carry_video_name_and_timestamp(tmp_path):
    vid = tmp_path / "vaal_drive.avi"
    make_video(vid, n_blur=0, n_still=0)
    extract_video(vid, tmp_path / "out", every=10)
    names = sorted(p.name for p in (tmp_path / "out" / "vaal_drive").glob("*.jpg"))
    # frame 10 at 30 fps = 333 ms
    assert names[1] == "vaal_drive_00000333.jpg"


def test_max_width_resizes(tmp_path):
    vid = tmp_path / "c.avi"
    make_video(vid, n_blur=0, n_still=0)
    extract_video(vid, tmp_path / "out", every=10, max_width=160)
    img = cv2.imread(str(next((tmp_path / "out" / "c").glob("*.jpg"))))
    assert img.shape[1] == 160


def test_unreadable_video_raises(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(RuntimeError):
        extract_video(bad, tmp_path / "out")


def test_find_videos_ignores_other_files(tmp_path):
    (tmp_path / "a.mp4").touch()
    (tmp_path / "notes.txt").touch()
    assert [p.name for p in find_videos(tmp_path)] == ["a.mp4"]


def test_split_is_by_video_deterministic_and_disjoint():
    names = [f"v{i}" for i in range(10)]
    s = split_by_video(names, 0.2, seed=1)
    assert len(s["val"]) == 2
    assert set(s["train"]).isdisjoint(s["val"])
    assert set(s["train"]) | set(s["val"]) == set(names)
    assert s == split_by_video(names, 0.2, seed=1)


def test_split_always_leaves_both_sides_nonempty():
    s = split_by_video(["a", "b"], 0.9)
    assert len(s["train"]) == 1 and len(s["val"]) == 1
    with pytest.raises(ValueError):
        split_by_video(["only"], 0.2)
