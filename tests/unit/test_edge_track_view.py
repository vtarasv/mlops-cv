"""The live application: newest-frame slot, tracking process, respawn."""

from __future__ import annotations

import itertools
import multiprocessing
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from mlops_cv.config.settings import EdgeTrackerSettings
from mlops_cv.edge.track_view import RESPAWN_S, Slot, Tracking, Tracks, pin

pytest.importorskip("trackers")

SPAWN = multiprocessing.get_context("spawn")
SHAPE = (48, 64)  # an I420 64 x 32 frame
BIG = (1080, 1280)  # an I420 1280 x 720 frame: a copy is slow enough to overlap writes


def test_the_slot_yields_the_newest_frame_once() -> None:
    slot = Slot.create(SHAPE, SPAWN)
    try:
        assert slot.newest(after=-1) is None
        for i in range(3):
            assert slot.put(np.full(SHAPE, i, np.uint8), i, i / 30)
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
        if got and len(got[-1].rows):
            return got
        time.sleep(0.01)
    raise AssertionError


@pytest.fixture
def tracking():
    tracking = Tracking(
        SPAWN, SHAPE, FakeDetector, EdgeTrackerSettings(), tuple(os.sched_getaffinity(0))
    )
    yield tracking
    tracking.stop()


def test_tracks_of_the_newest_frame_come_back_from_the_tracking_process(tracking) -> None:
    got = tracks_from(tracking, 0)
    newest = got[-1]
    assert newest.rows[:, :6].ravel().tolist() == pytest.approx([24, 8, 40, 24, 0.9, 1], abs=1e-3)
    assert newest.stamp == newest.index / 30
    assert list(newest.ms) == ["preprocess", "inference", "nms", "tracker"]
    assert [t.index for t in got] == sorted({t.index for t in got})  # each frame at most once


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
    tracking = Tracking(
        SPAWN, SHAPE, FakeDetector, EdgeTrackerSettings(), tuple(os.sched_getaffinity(0))
    )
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
