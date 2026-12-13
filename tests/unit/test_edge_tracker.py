"""The tracking stage: ByteTrack per merged class on frame timestamps, after any detector."""

from __future__ import annotations

import numpy as np
import pytest

from mlops_cv.config.settings import EdgeTrackerSettings

pytest.importorskip("trackers")

from mlops_cv.edge.tracker import Tracker, track  # noqa: E402

FPS = 30.0
BOX = (100.0, 100.0, 140.0, 130.0)


def rows(*dets: tuple[tuple[float, ...], float, int]) -> np.ndarray:
    """``(box, conf, class)`` triples -> the detector's ``(n, 6)`` rows."""
    return np.array([[*box, conf, cls] for box, conf, cls in dets], np.float32).reshape(-1, 6)


def ids(out: np.ndarray) -> set[int]:
    return set(out[:, 6].astype(int).tolist())


def test_a_track_keeps_its_id_while_seen() -> None:
    tracker = Tracker(EdgeTrackerSettings())
    out = [tracker.update(rows((BOX, 0.9, 1)), i / FPS) for i in range(10)]
    assert len(out[0]) == 0  # confirmed on its second update
    assert all(len(o) == 1 for o in out[1:])
    assert len(set().union(*map(ids, out[1:]))) == 1
    assert out[-1][0, :6].tolist() == pytest.approx([*BOX, 0.9, 1], abs=1e-3)


@pytest.mark.parametrize(("gap_s", "same_id"), [(0.5, True), (1.5, False)])
def test_a_lost_track_dies_after_one_second_of_timestamps(gap_s: float, same_id: bool) -> None:
    tracker = Tracker(EdgeTrackerSettings())
    for i in range(5):
        before = tracker.update(rows((BOX, 0.9, 0)), i / FPS)
    back = 4 / FPS + gap_s
    tracker.update(rows(), 5 / FPS)  # the object is missed
    tracker.update(rows((BOX, 0.9, 0)), back)
    after = tracker.update(rows((BOX, 0.9, 0)), back + 1 / FPS)
    assert (ids(after) == ids(before)) is same_id


def test_classes_are_tracked_apart() -> None:
    """The same box under two classes is two tracks; a class-agnostic tracker would merge them."""
    tracker = Tracker(EdgeTrackerSettings())
    for i in range(3):
        out = tracker.update(rows((BOX, 0.9, 0), (BOX, 0.8, 2)), i / FPS)
    assert sorted(out[:, 5].tolist()) == [0, 2]
    assert len(ids(out)) == 2


def test_boxes_under_the_activation_threshold_start_no_track() -> None:
    tracker = Tracker(EdgeTrackerSettings())
    out = [tracker.update(rows((BOX, 0.5, 1)), i / FPS) for i in range(5)]
    assert not any(len(o) for o in out)


class FakeDetector:
    """A detector meeting the protocol: one box at the letterbox centre, class 1."""

    imgsz = 64

    def forward(self, tensor: np.ndarray) -> np.ndarray:
        assert tensor.shape == (1, 3, 64, 64)
        out = np.zeros((4 + 3, 2), np.float32)  # two anchors, (cx, cy, w, h, 3 class scores)
        out[:, 0] = [32, 32, 16, 16, 0.1, 0.9, 0.1]
        out[:, 1] = [10, 10, 4, 4, 0.2, 0.1, 0.1]  # under the conf floor
        return out


def test_track_maps_a_frame_to_tracks_in_source_pixels_with_stage_times() -> None:
    tracker = Tracker(EdgeTrackerSettings())
    frame = np.zeros((32, 64, 3), np.uint8)  # letterboxed into 64 x 64 with 16 px pads
    for i in range(2):
        out, ms = track(FakeDetector(), tracker, frame, i / FPS)
    assert out[:, :6].ravel().tolist() == pytest.approx([24, 8, 40, 24, 0.9, 1], abs=1e-3)
    assert list(ms) == ["preprocess", "inference", "nms", "tracker"]
    assert all(v >= 0 for v in ms.values())


def test_the_tracker_floor_and_iou_are_the_runtime_predict_defaults() -> None:
    """One NMS setting on the device: the tracker's floor is the conf the runtime predicts at."""
    import inspect

    from mlops_cv.edge.runtime import NcnnDetector
    from mlops_cv.edge.tracker import NMS_IOU

    defaults = inspect.signature(NcnnDetector.predict).parameters
    assert EdgeTrackerSettings().conf_floor == defaults["conf"].default == 0.25
    assert NMS_IOU == defaults["iou"].default == 0.7


def test_track_takes_the_live_path_s_i420_frames() -> None:
    import cv2

    bgr = np.zeros((32, 64, 3), np.uint8)
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    tracker = Tracker(EdgeTrackerSettings())
    for i in range(2):
        out, _ = track(FakeDetector(), tracker, i420, i / FPS, cv2.COLOR_YUV2RGB_I420)
    assert out[:, :4].ravel().tolist() == pytest.approx([24, 8, 40, 24], abs=1e-3)
