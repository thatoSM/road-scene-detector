import pytest

from roadscene.openpilot_study import (
    check_budget,
    gpu_opt_in,
    parse_route,
    read_env_file,
    select_segments,
    summarise_counts,
    summary_markdown,
    too_hot,
)

ROUTE = "a2a0ccea32023010|2023-07-27--13-01-19"


def test_parse_route():
    assert parse_route(ROUTE) == ("a2a0ccea32023010", "2023-07-27--13-01-19", None)
    assert parse_route(ROUTE + "/4:6")[2] == "4:6"
    with pytest.raises(ValueError):
        parse_route("not a route")


@pytest.mark.parametrize("sel, expected", [
    (None, [0, 1, 2, 3, 4]), ("1", [1]), ("-1", [4]), ("1:3", [1, 2]), (":2", [0, 1]), ("3:", [3, 4]),
])
def test_select_segments(sel, expected):
    assert select_segments(sel, 5) == expected


def test_select_segment_out_of_range():
    with pytest.raises(ValueError):
        select_segments("9", 5)


def test_budget():
    ok, mb = check_budget([100_000_000, 200_000_000])
    assert ok and mb == 300
    ok, _ = check_budget([400_000_000, 200_000_000])
    assert not ok
    assert check_budget([500_000_000])[0]  # exactly at the cap is allowed


def test_env_and_gpu_flag(tmp_path):
    f = tmp_path / ".env"
    f.write_text("# comment\nROADSCENE_GPU=1\nOTHER = 'x'\n", encoding="utf-8")
    env = read_env_file(f)
    assert env == {"ROADSCENE_GPU": "1", "OTHER": "x"}
    assert gpu_opt_in(env)
    assert not gpu_opt_in({})
    assert not gpu_opt_in({"ROADSCENE_GPU": "0"})
    assert read_env_file(tmp_path / "missing") == {}


def test_too_hot():
    assert too_hot(80) and too_hot(91)
    assert not too_hot(79) and not too_hot(None)


def test_summary():
    counts = summarise_counts([[0, 0, 2], [], [0]], ["taxi", "bakkie", "pedestrian"])
    assert counts["taxi"]["total"] == 3 and counts["taxi"]["frames_with"] == 2
    assert counts["bakkie"]["total"] == 0
    md = summary_markdown(counts, 3, 50.0, "CPUExecutionProvider")
    assert "20.0 FPS" in md and "| taxi | 3 | 2 | 67% |" in md


def test_files_api_url_escapes_pipe():
    from roadscene.openpilot_study import files_api_url

    assert files_api_url(ROUTE).endswith("/a2a0ccea32023010%7C2023-07-27--13-01-19/files")


def test_pick_files():
    from roadscene.openpilot_study import pick_files

    listing = {"qlogs": ["l0", "l1", "l2"], "qcameras": ["c0", "", "c2"], "logs": ["big"] * 3}
    got = pick_files(listing, ("qlogs", "qcameras"), "1:")
    assert got == [(1, "qlogs", "l1"), (2, "qlogs", "l2"), (2, "qcameras", "c2")]
    assert pick_files({}, ("qlogs",), None) == []
