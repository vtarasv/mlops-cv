"""The live application: newest-frame slot, tracking process, respawn."""

from __future__ import annotations

import itertools
import multiprocessing
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from mlops_cv.config import Settings
from mlops_cv.config.settings import EdgeSettings, EdgeTrackerSettings, ModelLine
from mlops_cv.edge import track_view
from mlops_cv.edge.sources import Frame
from mlops_cv.edge.track_view import RESPAWN_S, Slot, Tracking, Tracks, pin

pytest.importorskip("trackers")

SPAWN = multiprocessing.get_context("spawn")
SHAPE = (48, 64)  # an I420 64 x 32 frame
LINE = ModelLine("yolo26n", 640)
BIG = (1080, 1280)  # an I420 1280 x 720 frame: a copy is slow enough to overlap writes


def test_the_slot_yields_the_newest_frame_once() -> None:
    slot = Slot.create(SHAPE, SPAWN)
    try:
        assert slot.newest(after=-1) is None
        for i in range(3):
            slot.put(np.full(SHAPE, i, np.uint8), i, i / 30)
        got = slot.newest(after=-1)
        assert got is not None
        data, index, stamp = got
        assert (index, stamp) == (2, 2 / 30)
        assert (data == 2).all()
        assert slot.newest(after=2) is None
    finally:
        slot.unlink()


def write_frames(slot: Slot, n: int) -> None:
    for i in range(n):
        slot.put(np.full(BIG, i % 256, np.uint8), i, float(i))


def test_a_frame_read_while_another_process_writes_is_never_torn() -> None:
    slot = Slot.create(BIG, SPAWN)
    writer = SPAWN.Process(target=write_frames, args=(slot, 2000))
    writer.start()
    reads, last = 0, -1
    try:
        while writer.is_alive() or reads == 0:
            got = slot.newest(after=last)
            if got is None:
                continue
            data, index, stamp = got
            assert index > last and stamp == index
            assert (data == index % 256).all(), f"frame {index} torn"
            last, reads = index, reads + 1
    finally:
        writer.join()
        slot.unlink()
    assert reads > 10


class FakeDetector:
    """One box at the letterbox centre, class 1, for any frame."""

    imgsz = 64

    def forward(self, tensor: np.ndarray) -> np.ndarray:
        out = np.zeros((4 + 3, 1), np.float32)
        out[:, 0] = [32, 32, 16, 16, 0.1, 0.9, 0.1]
        return out


def tracks_from(tracking: Tracking, first: int, timeout_s: float = 30.0) -> list[Tracks]:
    """Feed frames from index ``first`` at ~100 fps until a confirmed track comes back."""
    deadline = time.monotonic() + timeout_s
    got: list[Tracks] = []
    for index in itertools.count(first):
        assert time.monotonic() < deadline, "no tracks"
        tracking.put(np.zeros(SHAPE, np.uint8), index, index / 30)
        got += tracking.poll()
        if tracking.newest is not None and len(tracking.newest.rows):
            return got
        time.sleep(0.01)
    raise AssertionError


def start_tracking(cores: tuple[int, ...] | None = None) -> Tracking:
    cores = cores or tuple(os.sched_getaffinity(0))
    return Tracking(SPAWN, SHAPE, LINE, FakeDetector, EdgeTrackerSettings(), cores)


@pytest.fixture
def tracking():
    tracking = start_tracking()
    yield tracking
    tracking.stop()


def test_tracks_of_the_newest_frame_come_back_from_the_tracking_process(tracking) -> None:
    got = tracks_from(tracking, 0)
    newest = got[-1]
    assert newest.rows[:, :6].ravel().tolist() == pytest.approx([24, 8, 40, 24, 0.9, 1], abs=1e-3)
    assert newest.stamp == newest.index / 30
    assert list(newest.ms) == ["preprocess", "inference", "nms", "tracker"]
    assert newest.line == "yolo26n@640"
    assert newest is tracking.newest
    assert [t.index for t in got] == sorted({t.index for t in got})  # each frame at most once


def test_the_tracking_process_is_pinned_from_its_start() -> None:
    """Pinned by the video process too, so imports and the model load never run on its core."""
    core = max(os.sched_getaffinity(0))
    tracking = start_tracking((core,))
    try:
        assert os.sched_getaffinity(tracking.process.pid) == {core}  # type: ignore[union-attr]
    finally:
        tracking.stop()


def test_a_dead_tracking_process_leaves_no_tracks_until_the_new_one_sends_some(tracking) -> None:
    tracks_from(tracking, 0)
    tracking.process.kill()  # type: ignore[union-attr]
    tracking.process.join()  # type: ignore[union-attr]
    tracking.poll()
    assert tracking.process is None and tracking.newest is None


def test_a_killed_tracking_process_is_respawned_after_a_second(tracking) -> None:
    tracks_from(tracking, 0)
    first = tracking.process
    assert first is not None
    first.kill()
    first.join()
    killed = time.monotonic()
    got = tracks_from(tracking, 1000)
    assert tracking.process is not first and tracking.process.is_alive()  # type: ignore[union-attr]
    assert time.monotonic() - killed >= RESPAWN_S
    assert got[-1].index >= 1000


def run_tracking(pids) -> None:
    """A stand-in video process: starts tracking, reports its pid, feeds no frame."""
    tracking = start_tracking()
    pids.put(tracking.process.pid)  # type: ignore[union-attr]
    threading.Event().wait()


def test_a_tracking_process_ends_when_its_video_process_is_killed() -> None:
    pids = SPAWN.Queue()
    video = SPAWN.Process(target=run_tracking, args=(pids,))
    video.start()
    child = pids.get(timeout=30)
    video.kill()
    video.join()
    deadline = time.monotonic() + 30
    while Path(f"/proc/{child}").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not Path(f"/proc/{child}").exists()


def test_pin_pins_threads_started_before_it() -> None:
    before = os.sched_getaffinity(0)
    core = min(before)
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    try:
        pin((core,))
        assert os.sched_getaffinity(thread.native_id) == {core}  # type: ignore[arg-type]
    finally:
        stop.set()
        thread.join()
        pin(tuple(before))


class StubTracking:
    """The video loop's view of tracking: one track update every third frame, never alive."""

    process = None
    newest = None

    def __init__(self) -> None:
        self.frames = 0

    def put(self, frame: np.ndarray, index: int, stamp: float) -> None:
        self.frames += 1

    def poll(self) -> list:
        return [object()] if self.frames % 3 == 0 else []

    def stop(self) -> None:
        pass


def test_the_video_loop_logs_rates_gaps_and_drops(caplog) -> None:
    """30 fps arrivals with two frames missing at 5 s: 2 dropped, a 100 ms gap."""
    arrivals = [i / 30 for i in range(400) if i not in (150, 151)]
    frames = (Frame(np.zeros(SHAPE, np.uint8), i, str(i), t, t) for i, t in enumerate(arrivals))
    tracking = StubTracking()
    with caplog.at_level("INFO"):
        track_view.run(frames, tracking, fps=30)  # type: ignore[arg-type]
    (line,) = [r.message for r in caplog.records if "frames/s" in r.message]
    assert line.startswith("29.80 frames/s, 2 dropped (max gap 100 ms), 9.90 tracks/s")
    assert line.endswith("tracking down")
    assert tracking.frames == 398


def test_model_dir_is_the_line_s_served_ncnn_export() -> None:
    edge = EdgeSettings(models_dir=Path("/m"))
    expected = Path("/m/yolo26n-320/ncnn-fp16-320_ncnn_model")
    assert track_view.model_dir(edge, ModelLine("yolo26n", 320)) == expected


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Settings whose served line has a model dir, and every core this process may use."""
    cores = tuple(sorted(os.sched_getaffinity(0)))
    edge = EdgeSettings(models_dir=tmp_path, video_cores=cores, tracking_cores=cores)
    track_view.model_dir(edge, edge.served_line).mkdir(parents=True)
    settings = Settings(edge=edge)
    monkeypatch.setattr(track_view, "get_settings", lambda: settings)
    return settings


def test_main_refuses_cores_this_machine_lacks(settings, caplog) -> None:
    settings.edge.tracking_cores = (4096,)
    with caplog.at_level("ERROR"):
        assert track_view.main([]) == 2
    assert "4096" in caplog.text and "EDGE__" in caplog.text


def test_pull_only_pulls_both_lines_into_their_model_dirs(settings, monkeypatch, capsys) -> None:
    pulls = []
    monkeypatch.setattr(
        track_view, "pull_model", lambda version, dst, line: pulls.append((line, dst)) or dst
    )
    assert track_view.main(["--pull-only"]) == 0
    edge = settings.edge
    assert pulls == [
        (line, track_view.model_dir(edge, line).parent)
        for line in (edge.served_line, edge.fallback_line)
    ]


def test_a_camera_that_stops_ends_the_run_with_a_logged_error(
    settings, monkeypatch, caplog
) -> None:
    code = "import sys; sys.stdout.buffer.write(bytes(1280 * 1080))"  # one frame, then exit
    monkeypatch.setattr(track_view, "camera_command", lambda edge: [sys.executable, "-c", code])
    monkeypatch.setattr(track_view, "Tracking", lambda *args: StubTracking())
    with caplog.at_level("ERROR"):
        assert track_view.main([]) == 1
    assert "stopped" in caplog.text
