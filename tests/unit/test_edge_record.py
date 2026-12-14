"""Golden: the names and the dump format the edge bench and the desktop gate share."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from mlops_cv.tracking import edge_record

# The dump as it lands on the record run: frame file name -> rows of x1 y1 x2 y2 conf cls.
GOLDEN_DUMP = (
    '{"uav0000009_03358_v_0000001.jpg": [[10.5, 20.25, 30.0, 40.75, 0.875, 1.0]], '
    '"uav0000009_03358_v_0000012.jpg": []}'
)


def test_names_are_pinned() -> None:
    assert edge_record.detections_path("pi5", "ncnn-fp16-640") == (
        "edge/pi5/ncnn-fp16-640/detections.json"
    )
    assert edge_record.report_path("pi5") == "edge/pi5.md"
    assert edge_record.tracking_report_path("pi5") == "edge/pi5-tracking.md"
    assert edge_record.device_dir("pi5") == "edge/pi5"
    assert edge_record.shown_dir("pi5") == "edge/pi5/shown"
    assert edge_record.package_tag("pi5", "ncnn") == "optimize.pi5.ncnn"
    assert edge_record.measured_tag("pi5") == "optimize.measured.pi5"


def test_dump_is_pinned_and_round_trips() -> None:
    dets = {
        "uav0000009_03358_v_0000001.jpg": np.array([[10.5, 20.25, 30, 40.75, 0.875, 1]]),
        "uav0000009_03358_v_0000012.jpg": np.zeros((0, 6), np.float32),
    }
    assert json.dumps(edge_record.to_payload(dets)) == GOLDEN_DUMP
    back = edge_record.from_payload(json.loads(GOLDEN_DUMP))
    assert back["uav0000009_03358_v_0000012.jpg"].shape == (0, 6)
    for name, rows in dets.items():
        np.testing.assert_array_equal(back[name], rows.astype(np.float32))


def test_package_versions_read_back_only_this_device() -> None:
    tags = {
        "optimize.pi5.ncnn": "1.0",
        "optimize.pi5.numpy": "2.4.6",
        "optimize.jetson.ncnn": "0.9",
        "optimize.measured.pi5": "true",
    }
    assert edge_record.package_versions(tags, "pi5") == {"ncnn": "1.0", "numpy": "2.4.6"}


# The tracks dump: frame file name -> rows of x1 y1 x2 y2 conf cls track_id.
GOLDEN_TRACKS = (
    '{"uav0000009_03358_v_0000001.jpg": [[10.5, 20.25, 30.0, 40.75, 0.875, 1.0, 7.0]], '
    '"uav0000009_03358_v_0000002.jpg": []}'
)


def test_tracks_dump_is_pinned_and_round_trips() -> None:
    assert edge_record.tracks_path("pi5", "ncnn-fp16-640") == "edge/pi5/ncnn-fp16-640/tracks.json"
    tracks = {
        "uav0000009_03358_v_0000001.jpg": np.array([[10.5, 20.25, 30, 40.75, 0.875, 1, 7]]),
        "uav0000009_03358_v_0000002.jpg": np.zeros((0, 7)),
    }
    assert json.dumps(edge_record.to_payload(tracks)) == GOLDEN_TRACKS
    back = edge_record.tracks_from_payload(json.loads(GOLDEN_TRACKS))
    assert back["uav0000009_03358_v_0000002.jpg"].shape == (0, 7)
    np.testing.assert_array_equal(back["uav0000009_03358_v_0000001.jpg"][0, 6], 7)


# One line of the per-shown-frame record, the same for replay and camera.
GOLDEN_SHOWN = (
    '{"frame":"uav0000009_03358_v_0000012.jpg","arrival_s":0.4,'
    '"drawn":"uav0000009_03358_v_0000009.jpg","drawn_arrival_s":0.3,'
    '"tracks":[[10.5,20.25,30.0,40.75,0.875,1.0,7.0]],"line":"yolo26n@320","level":1}'
)


def test_shown_frame_record_is_pinned_and_round_trips() -> None:
    assert (
        edge_record.shown_path("pi5", "replay-ladder-on") == "edge/pi5/shown/replay-ladder-on.jsonl"
    )
    line = edge_record.ShownFrame(
        frame="uav0000009_03358_v_0000012.jpg",
        arrival_s=0.4,
        drawn="uav0000009_03358_v_0000009.jpg",
        drawn_arrival_s=0.3,
        tracks=[[10.5, 20.25, 30, 40.75, 0.875, 1, 7]],
        line="yolo26n@320",
        level=1,
    )
    assert edge_record.shown_line(line) == GOLDEN_SHOWN + "\n"
    assert edge_record.read_shown(edge_record.shown_line(line) * 2) == [line, line]


def test_a_shown_record_reads_back_as_the_tracks_drawn_per_shown_frame() -> None:
    blank = '{"frame":"uav0000009_03358_v_0000013.jpg","arrival_s":0.43,"level":2}'
    frames = edge_record.read_shown(f"{GOLDEN_SHOWN}\n{blank}\n")
    assert [f.level for f in frames] == [1, 2]
    drawn = edge_record.shown_tracks(frames)
    assert list(drawn) == ["uav0000009_03358_v_0000012.jpg", "uav0000009_03358_v_0000013.jpg"]
    np.testing.assert_array_equal(
        drawn["uav0000009_03358_v_0000012.jpg"], [[10.5, 20.25, 30, 40.75, 0.875, 1, 7]]
    )
    assert drawn["uav0000009_03358_v_0000013.jpg"].shape == (0, 7)


def test_a_frame_shown_twice_reads_back_as_its_last_showing() -> None:
    """The later showing is what stays on screen until the next frame."""
    again = '{"frame":"uav0000009_03358_v_0000012.jpg","arrival_s":0.5,"level":3}'
    drawn = edge_record.shown_tracks(edge_record.read_shown(f"{GOLDEN_SHOWN}\n{again}"))
    assert drawn["uav0000009_03358_v_0000012.jpg"].shape == (0, 7)


def test_a_frame_shown_without_boxes_names_no_drawn_frame() -> None:
    """Before the first tracks, or while tracking is down: the video still shows the frame."""
    blank = edge_record.ShownFrame(frame="12", arrival_s=1.0, level=2)
    assert (blank.drawn, blank.drawn_arrival_s, blank.tracks, blank.line) == (None, None, [], None)


def test_a_level_off_the_ladder_is_refused() -> None:
    with pytest.raises(ValidationError):
        edge_record.ShownFrame(frame="12", arrival_s=1.0, level=4)


# A tracking pass's timings: per-frame ms per stage in the tracks dump's frame order, 1 Hz thermals.
GOLDEN_TIMINGS = (
    '{"threads":4,"stages_ms":{"decode":[33.5,30.0],"tracker":[2.25,2.5]},'
    '"thermal":[{"t_s":0.0,"temp_c":81.5,"arm_mhz":2400.0}]}'
)


def test_tracking_timings_are_pinned_and_round_trip() -> None:
    assert edge_record.timings_path("pi5", "ncnn-fp16-640") == "edge/pi5/ncnn-fp16-640/timings.json"
    timings = edge_record.TrackingTimings(
        threads=4,
        stages_ms={"decode": [33.5, 30.0], "tracker": [2.25, 2.5]},
        thermal=[edge_record.ThermalSample(t_s=0, temp_c=81.5, arm_mhz=2400)],
    )
    assert timings.model_dump_json() == GOLDEN_TIMINGS
    assert edge_record.TrackingTimings.model_validate_json(GOLDEN_TIMINGS) == timings


def test_the_thread_count_tag_is_pinned_and_not_read_as_a_package() -> None:
    assert edge_record.threads_tag("pi5") == "optimize.threads.pi5"
    assert edge_record.package_versions({edge_record.threads_tag("pi5"): "4"}, "pi5") == {}


def test_packages_path_is_pinned() -> None:
    assert (
        edge_record.packages_path("pi5", "torch-fp32-640")
        == "edge/pi5/torch-fp32-640/packages.json"
    )
