"""The production tracking scorer: TrackEval glue, the paired bootstrap and time-to-track."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mlops_cv.data import visdrone_vid
from mlops_cv.evaluation import track_scores

PERSON, CAR = 1, 4  # raw VisDrone categories: merged person, vehicle


def _image(
    name: str,
    categories: list[int],
    boxes: list,
    track_ids: list[int],
    sequence: str = "s",
    frame: int = 1,
) -> visdrone_vid.Image:
    return visdrone_vid.Image(
        name,
        Path(name),
        100,
        100,
        np.array(boxes, float).reshape(-1, 4),
        np.array(categories, int),
        np.array(track_ids),
        np.zeros((0, 4)),
        sequence,
        frame,
    )


def _tracks_from_gt(images: list[visdrone_vid.Image]) -> list[np.ndarray]:
    return [
        np.column_stack(
            [
                im.boxes[:, :2],
                im.boxes[:, :2] + im.boxes[:, 2:],
                np.ones(len(im.boxes)),
                visdrone_vid.merged(im.categories),
                im.track_ids,
            ]
        )
        for im in images
    ]


def _clip(sequence: str, frames: int = 4) -> list[visdrone_vid.Image]:
    """A person and a car moving, one id each."""
    return [
        _image(
            f"{sequence}{f}",
            [PERSON, CAR],
            [[f, 0, 10, 10], [50, 50 + f, 10, 10]],
            [1, 2],
            sequence,
            f + 1,
        )
        for f in range(frames)
    ]


def test_mot_files_split_by_class_and_number_frames_per_sequence() -> None:
    images = [
        _image("a1", [PERSON, CAR], [[0, 0, 10, 10], [50, 50, 10, 10]], [7, 8], "a"),
        _image("b1", [CAR], [[5, 5, 10, 10]], [9], "b"),
    ]
    tracked = [np.array([[0, 0, 10, 10, 0.9, 1, 3]]), np.zeros((0, 7))]
    lines, seq_info = track_scores.mot_files(images, tracked)
    assert seq_info == {"a": 1, "b": 1}
    assert lines[0, "gt", "a"] == ["1,7,0.0,0.0,10.0,10.0,1,1,1"]
    assert lines[1, "gt", "b"] == ["1,9,5.0,5.0,10.0,10.0,1,1,1"]
    assert lines[1, "trk", "a"] == ["1,3,0.0,0.0,10.0,10.0,0.9,-1,-1,-1"]


def test_ground_truth_fed_back_as_tracks_scores_perfectly() -> None:
    """The scorer's wiring: HOTA = IDF1 = 1.0, combined and per present class."""
    pytest.importorskip("trackeval")
    images = _clip("a") + _clip("b")
    perfect = track_scores.readings(images, _tracks_from_gt(images))
    for prefix in ("track", "track/person", "track/vehicle"):
        assert perfect[f"{prefix}/HOTA"] == pytest.approx(1.0)
        assert perfect[f"{prefix}/IDF1"] == pytest.approx(1.0)
        assert perfect[f"{prefix}/IDSW"] == 0
    assert perfect["track/two-three-wheeler/HOTA"] == 0  # absent here, so det-averaging matters


def test_scores_land_under_the_tracking_keys() -> None:
    """Golden: H06 records them under the variant's device label, found again by these keys."""
    pytest.importorskip("trackeval")
    from mlops_cv.tracking.metric_keys import variant_device_tracking_prefix

    images = _clip("a")
    prefix = variant_device_tracking_prefix("ncnn-fp16-640", "pi5")
    keys = track_scores.readings(images, _tracks_from_gt(images), prefix=prefix).keys()
    assert {
        "optimize/ncnn-fp16-640/device/pi5/tracking/HOTA",
        "optimize/ncnn-fp16-640/device/pi5/tracking/IDSW",
        "optimize/ncnn-fp16-640/device/pi5/tracking/person/IDF1",
        "optimize/ncnn-fp16-640/device/pi5/tracking/two-three-wheeler/AssA",
    } <= keys


def test_reading_keys_are_built_from_the_scorers_own_fields() -> None:
    assert track_scores.READINGS == ("HOTA", "DetA", "AssA", "IDF1", "IDSW")
    assert track_scores.reading_key("p", "IDF1") == "p/IDF1"
    assert track_scores.reading_key("p", "AssA", "vehicle") == "p/vehicle/AssA"
    with pytest.raises(ValueError, match="MOTA"):
        track_scores.reading_key("p", "MOTA")


def test_bootstrap_refuses_sides_scored_on_different_sequences() -> None:
    pytest.importorskip("trackeval")
    ab, abc = _clip("a") + _clip("b"), _clip("a") + _clip("b") + _clip("c")
    with pytest.raises(ValueError, match="different sequences"):
        track_scores.paired_bootstrap(
            track_scores.class_sequences(ab, _tracks_from_gt(ab)),
            track_scores.class_sequences(abc, _tracks_from_gt(abc)),
        )


def test_one_track_matches_one_object() -> None:
    """Two people under one track: only the better-covered one is tracked in that frame."""
    images = [_image("a1", [PERSON, PERSON], [[0, 0, 10, 10], [1, 0, 10, 10]], [1, 2], "a")]
    one = [np.array([[1, 0, 11, 10, 0.9, 0, 5]])]
    seconds = track_scores.time_to_track(images, one, fps=30)
    assert seconds[1] == 0 and np.isnan(seconds[0])


def test_id_switches_lower_hota_but_not_detection() -> None:
    pytest.importorskip("trackeval")
    images = _clip("a")
    switched = _tracks_from_gt(images)
    for rows in switched[2:]:
        rows[:, 6] += 10
    out = track_scores.readings(images, switched, prefix="x")
    assert out["x/IDSW"] == 2 and out["x/DetA"] == pytest.approx(1.0)
    assert out["x/HOTA"] < 1


def test_paired_bootstrap_of_identical_sides_is_zero() -> None:
    pytest.importorskip("trackeval")
    images = _clip("a") + _clip("b") + _clip("c")
    results = track_scores.class_sequences(images, _tracks_from_gt(images))
    assert track_scores.paired_bootstrap(results, results, resamples=20) == {
        "HOTA": (0.0, 0.0, 0.0),
        "IDF1": (0.0, 0.0, 0.0),
    }


def test_paired_bootstrap_brackets_a_worse_candidate() -> None:
    """Missing one sequence's tracks: Δ is negative and the interval holds it."""
    pytest.importorskip("trackeval")
    images = _clip("a") + _clip("b") + _clip("c")
    base = track_scores.class_sequences(images, _tracks_from_gt(images))
    worse = [
        rows if im.sequence != "c" else rows[:0]
        for im, rows in zip(images, _tracks_from_gt(images), strict=True)
    ]
    cand = track_scores.class_sequences(images, worse)

    out = track_scores.paired_bootstrap(base, cand, resamples=200)

    for delta, lo, hi in out.values():
        assert delta < 0
        assert lo <= delta <= hi <= 0


def test_time_to_track_runs_from_first_visible_frame_to_first_covering_track() -> None:
    images = _clip("a", frames=5)
    tracked = _tracks_from_gt(images)
    for rows in tracked[:2]:
        rows[0, :4] += 20  # the person's track sits off it for two frames
    tracked[0] = tracked[0][:1]  # the car's track starts in the second frame
    for rows in tracked:
        rows[:, 6] += 100  # ids need not match the ground truth's

    seconds = track_scores.time_to_track(images, tracked, fps=10)

    assert sorted(seconds.tolist()) == pytest.approx([0.1, 0.2])  # car, person


def test_an_object_no_track_covers_has_no_time_to_track() -> None:
    images = _clip("a", frames=2)
    wrong_class = [rows.copy() for rows in _tracks_from_gt(images)]
    for rows in wrong_class:
        rows[:, 5] = 2  # every track says two-three-wheeler
    assert np.isnan(track_scores.time_to_track(images, wrong_class, fps=30)).all()
