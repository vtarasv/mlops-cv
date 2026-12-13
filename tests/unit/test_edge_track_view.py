"""The live application: newest-frame slot, tracking process, respawn."""

from __future__ import annotations

import io
import itertools
import multiprocessing
import os
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from mlops_cv.config import Settings
from mlops_cv.config.settings import (
    EdgeDegradationSettings,
    EdgeSettings,
    EdgeTrackerSettings,
    ModelLine,
)
from mlops_cv.edge import track_view
from mlops_cv.edge.sources import Frame
from mlops_cv.edge.track_view import RESPAWN_S, Slot, Tracking, Tracks, pin
from mlops_cv.edge.video import Status
from mlops_cv.tracking import edge_record
from mlops_cv.tracking.edge_record import Level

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
    return Tracking(SPAWN, SHAPE, ((str(LINE), FakeDetector),), EdgeTrackerSettings(), cores)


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


class SmallFakeDetector(FakeDetector):
    """FakeDetector's box at half the input size: the same frame box."""

    imgsz = 32

    def forward(self, tensor: np.ndarray) -> np.ndarray:
        out = super().forward(tensor)
        out[:4] /= 2
        return out


def test_a_switched_line_runs_on_the_same_tracker() -> None:
    lines = (("yolo26n@640", FakeDetector), ("yolo26n@320", SmallFakeDetector))
    tracking = Tracking(SPAWN, SHAPE, lines, EdgeTrackerSettings(), tuple(os.sched_getaffinity(0)))
    try:
        before = tracks_from(tracking, 0)[-1]
        tracking.use("yolo26n@320")
        deadline = time.monotonic() + 30
        for index in itertools.count(before.index + 1):
            assert time.monotonic() < deadline, "no tracks from the fallback line"
            tracking.put(np.zeros(SHAPE, np.uint8), index, index / 30)
            tracking.poll()
            if (newest := tracking.newest) is not None and newest.line == "yolo26n@320":
                break
            time.sleep(0.01)
        assert newest.rows[:, :6].ravel().tolist() == pytest.approx(
            [24, 8, 40, 24, 0.9, 1], abs=1e-3
        )
        assert newest.rows[0, 6] == before.rows[0, 6]  # the same track id: tracker state kept
    finally:
        tracking.stop()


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
        self.uses: list[str] = []

    def put(self, frame: np.ndarray, index: int, stamp: float) -> None:
        self.frames += 1

    def use(self, line: str) -> None:
        if not self.uses or self.uses[-1] != line:
            self.uses.append(line)

    def poll(self) -> list:
        return [object()] if self.frames % 3 == 0 else []

    def stop(self) -> None:
        pass


def test_the_video_loop_logs_rates_gaps_drops_and_temperature(caplog, monkeypatch) -> None:
    """30 fps arrivals with two frames missing at 5 s: 2 dropped, a 100 ms gap."""
    monkeypatch.setattr(track_view, "temperature", lambda: 61.5)
    arrivals = [i / 30 for i in range(400) if i not in (150, 151)]
    frames = (Frame(np.zeros(SHAPE, np.uint8), i, str(i), t, t) for i, t in enumerate(arrivals))
    tracking = StubTracking()
    with caplog.at_level("INFO"):
        track_view.run(frames, tracking, 30, Sink(), track_view.Showing())  # type: ignore[arg-type]
    (line,) = [r.message for r in caplog.records if "frames/s" in r.message]
    assert line.startswith("29.80 frames/s, 2 dropped (max gap 100 ms), 9.90 tracks/s")
    assert line.endswith("61.5 °C, tracking down")
    assert tracking.frames == 398


class Sink:
    """The encoder's view: what was written; it accepts every frame from ``up`` on."""

    def __init__(self, up: int = 0) -> None:
        self.got: list = []
        self.up = up

    def write(self, i420: np.ndarray) -> bool:
        self.got.append(i420)
        return len(self.got) > self.up

    def close(self) -> None:
        pass


ROW = [8.0, 4.0, 40.0, 20.0, 0.9, 1.0, 7.0]
MS = {"preprocess": 4.0, "inference": 68.4, "nms": 0.7, "tracker": 0.3}


class LateTracking(StubTracking):
    """From frame ``up`` on, tracks of every third frame, back two frames later."""

    def __init__(self, up: int = 0) -> None:
        super().__init__()
        self.up = up

    def poll(self) -> list:
        index = self.frames - 1
        if index < self.up or index % 3:
            return []
        self.newest = Tracks(index - 2, (index - 2) / 30, np.array([ROW]), MS, "yolo26n@640")
        return [self.newest]


def replay_frames(n: int) -> list[Frame]:
    """Replay-named frames at 30 fps, arriving 1 s after their stamps."""
    zeros = np.zeros(SHAPE, np.uint8)
    return [Frame(zeros, i, f"seq_{i:07d}.jpg", i / 30, 1 + i / 30) for i in range(n)]


def test_each_shown_frame_is_recorded_with_the_tracks_drawn_into_it() -> None:
    frames, record, encoder = replay_frames(9), io.StringIO(), Sink()
    showing = track_view.Showing()
    track_view.run(iter(frames), LateTracking(up=4), 30, encoder, showing, record)  # type: ignore[arg-type]
    shown = edge_record.read_shown(record.getvalue())
    assert [s.frame for s in shown] == [f.name for f in frames]
    assert [s.arrival_s for s in shown] == [f.arrival for f in frames]
    before, after = shown[:6], shown[6:]
    assert all(s.level == 2 and s.drawn is None and s.line is None for s in before)
    assert [s.drawn for s in after] == ["seq_0000004.jpg"] * 3  # tracks came back with frame 6
    assert {s.drawn_arrival_s for s in after} == {frames[4].arrival}
    assert all(s.level == 0 and s.line == "yolo26n@640" and s.tracks == [ROW] for s in after)
    boxed = [e is not f.i420 for e, f in zip(encoder.got, frames, strict=True)]
    assert boxed == [False] * 6 + [True] * 3
    assert (showing.frames, showing.updates, showing.level) == (9, 1, 0)


def test_frames_the_encoder_dropped_were_not_shown() -> None:
    """While MediaMTX is away: no record line, and the page's frame rate doesn't count them."""
    frames, record, showing = replay_frames(9), io.StringIO(), track_view.Showing()
    track_view.run(iter(frames), StubTracking(), 30, Sink(up=5), showing, record)  # type: ignore[arg-type]
    shown = edge_record.read_shown(record.getvalue())
    assert [s.frame for s in shown] == [f.name for f in frames[5:]]
    assert showing.frames == 4


SERVED, FALLBACK = "yolo26n@640", "yolo26n@320"


def degradation() -> track_view.Degradation:
    return track_view.Degradation(EdgeDegradationSettings(), SERVED, FALLBACK)


def feed(lad: track_view.Degradation, start: float, end: float, ms: float, line: str) -> list[str]:
    """One track set of ``line`` every ``ms`` from ``start`` to ``end`` s: the line after each."""
    out, t = [], start
    while t < end - 1e-9:
        lad.step(t, [Tracks(0, t, np.zeros((0, 7)), {"inference": ms}, line)])
        out.append(lad.line)
        t += ms / 1000
    return out


def test_the_served_line_below_5_hz_for_3_s_drops_to_the_fallback() -> None:
    lad = degradation()
    assert set(feed(lad, 0, 2.9, 250, SERVED)) == {SERVED}  # 4 Hz, not yet 3 s
    assert feed(lad, 2.9, 3.2, 250, SERVED)[-1] == FALLBACK
    assert lad.reduced


def test_one_set_at_5_hz_restarts_the_3_s() -> None:
    lad = degradation()
    feed(lad, 0, 2.5, 250, SERVED)
    feed(lad, 2.5, 2.7, 200, SERVED)  # 5 Hz is not below 5 Hz
    assert set(feed(lad, 2.7, 5.6, 250, SERVED)) == {SERVED}
    assert feed(lad, 5.6, 6.0, 250, SERVED)[-1] == FALLBACK


def test_the_fallback_predicting_7_hz_for_10_s_returns_to_the_served_line() -> None:
    lad = degradation()
    feed(lad, 0, 3.25, 250, SERVED)
    # 30 ms x 4.3 = 129 ms: the served line predicted at 7.75 Hz
    assert set(feed(lad, 3.25, 13.2, 30, FALLBACK)) == {FALLBACK}
    assert feed(lad, 13.2, 13.4, 30, FALLBACK)[-1] == SERVED
    assert not lad.reduced


def test_between_5_and_7_hz_neither_line_switches() -> None:
    """The hysteresis: 35 ms x 4.3 = 150.5 ms predicts 6.6 Hz; the served line at 6 Hz stays."""
    lad = degradation()
    assert set(feed(lad, 0, 60, 1000 / 6, SERVED)) == {SERVED}
    feed(lad, 60, 63.5, 250, SERVED)
    assert set(feed(lad, 63.5, 123.5, 35, FALLBACK)) == {FALLBACK}


def test_no_rate_restarts_the_count() -> None:
    """Tracking down or the camera lost: no track sets, so neither condition holds."""
    lad = degradation()
    feed(lad, 0, 2.5, 250, SERVED)
    lad.reset()
    assert lad.line == SERVED
    assert set(feed(lad, 2.7, 5.6, 250, SERVED)) == {SERVED}


def test_a_set_of_the_line_left_behind_is_rated_as_its_own_line() -> None:
    """The set in flight at a switch: a served-line set after dropping counts at its own rate."""
    lad = degradation()
    feed(lad, 0, 3.25, 250, SERVED)
    feed(lad, 3.25, 12, 30, FALLBACK)
    feed(lad, 12, 12.25, 250, SERVED)  # 4 Hz: restarts the 10 s
    assert set(feed(lad, 12.25, 22.2, 30, FALLBACK)) == {FALLBACK}


class LoadedTracking(StubTracking):
    """Tracks every third frame: served line at 4 Hz, fallback at 30 ms; none from ``down``."""

    def __init__(self, down: int | None = None) -> None:
        super().__init__()
        self.down = down

    def poll(self) -> list:
        index, line = self.frames - 1, self.uses[-1] if self.uses else SERVED
        if self.down is not None and index >= self.down:
            self.newest = None
            return []
        if index % 3:
            return []
        ms = {"inference": 250.0 if line == SERVED else 30.0}
        self.newest = Tracks(index, index / 30, np.array([ROW]), ms, line)
        return [self.newest]


def test_the_loop_drops_a_slow_served_line_and_records_l1(caplog, monkeypatch) -> None:
    monkeypatch.setattr(track_view, "temperature", lambda: 71.0)
    frames, record = replay_frames(150), io.StringIO()  # 5 s
    tracking, showing = LoadedTracking(), track_view.Showing()
    with caplog.at_level("INFO"):
        track_view.run(iter(frames), tracking, 30, Sink(), showing, record, degradation())  # type: ignore[arg-type]
    assert "level L1 reduced detector at " in caplog.text and "s, 71.0 °C" in caplog.text
    shown = edge_record.read_shown(record.getvalue())
    levels = [s.level for s in shown]
    assert levels[0] == Level.NORMAL and levels[-1] == Level.REDUCED_DETECTOR
    switched = levels.index(Level.REDUCED_DETECTOR)
    assert shown[switched].arrival_s - shown[0].arrival_s == pytest.approx(3.0, abs=0.1)
    assert tracking.uses == [SERVED, FALLBACK]
    assert shown[-1].line == FALLBACK
    assert showing.level == Level.REDUCED_DETECTOR


def test_without_degradation_a_slow_served_line_stays() -> None:
    frames, record, tracking = replay_frames(150), io.StringIO(), LoadedTracking()
    track_view.run(iter(frames), tracking, 30, Sink(), track_view.Showing(), record)  # type: ignore[arg-type]
    assert {s.level for s in edge_record.read_shown(record.getvalue())} == {Level.NORMAL}
    assert tracking.uses == []


def test_tracking_down_outranks_l1() -> None:
    frames, record = replay_frames(150), io.StringIO()
    tracking = LoadedTracking(down=130)
    track_view.run(iter(frames), tracking, 30, Sink(), track_view.Showing(), record, degradation())  # type: ignore[arg-type]
    levels = [s.level for s in edge_record.read_shown(record.getvalue())]
    assert levels[100] == Level.REDUCED_DETECTOR and levels[130:] == [Level.TRACKING_DOWN] * 20


LOST = np.full(SHAPE, 9, np.uint8)


def test_lost_camera_frames_are_shown_as_they_come_at_l3() -> None:
    frames = replay_frames(12)
    frames[6:9] = [Frame(LOST, i, str(i), i / 30, 1 + i / 30, lost=True) for i in range(6, 9)]
    record, encoder, tracking = io.StringIO(), Sink(), LateTracking()
    track_view.run(iter(frames), tracking, 30, encoder, track_view.Showing(), record, degradation())  # type: ignore[arg-type]
    shown = edge_record.read_shown(record.getvalue())
    assert [s.level for s in shown[6:9]] == [Level.CAMERA_LOST] * 3
    assert all(s.drawn is None and s.tracks == [] for s in shown[6:9])
    assert all(e is LOST for e in encoder.got[6:9])  # no boxes over it
    assert shown[9].level == Level.NORMAL and shown[9].tracks == [
        ROW
    ]  # back at the next real frame
    assert tracking.frames == 9  # lost frames never reach tracking


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(track_view.time, "monotonic", lambda: now[0])
    return now


def test_the_status_line_is_what_the_operator_reads(clock, monkeypatch) -> None:
    monkeypatch.setattr(track_view, "temperature", lambda: 61.5)
    showing = track_view.Showing()
    rows = np.array([ROW, ROW, [*ROW[:5], 0, 8]])
    showing.newest = Tracks(3, 0.1, rows, MS, "yolo26n@640")
    showing.drawn = track_view.Drawn("3", 100.8, rows.tolist(), "yolo26n@640")
    showing.level, showing.frames, showing.updates = 0, 30, 10
    clock[0] = 101.0
    assert showing.status() == Status(
        level=0,
        line="yolo26n@640",
        fps=30.0,
        detector_hz=10.0,
        infer_ms=68,
        frame_age_ms=200,
        temp_c=61.5,
        counts={"vehicle": 2, "person": 1},
        total=3,
    )
    clock[0] = 103.0  # frames stopped: rates fall to 0, the drawn frame keeps ageing
    later = showing.status()
    assert (later.fps, later.detector_hz, later.frame_age_ms) == (0.0, 0.0, 2200)


def test_the_status_line_while_tracking_is_down(clock, monkeypatch) -> None:
    monkeypatch.setattr(track_view, "temperature", lambda: (_ for _ in ()).throw(OSError))
    showing = track_view.Showing()
    showing.frames = 15
    clock[0] = 100.5
    assert showing.status() == Status(
        level=2,
        line=None,
        fps=30.0,
        detector_hz=0.0,
        infer_ms=None,
        frame_age_ms=None,
        temp_c=None,
        counts={},
        total=0,
    )


def test_model_dir_is_the_line_s_served_ncnn_export() -> None:
    edge = EdgeSettings(models_dir=Path("/m"))
    expected = Path("/m/yolo26n-320/ncnn-fp16-320_ncnn_model")
    assert track_view.model_dir(edge, ModelLine("yolo26n", 320)) == expected


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Settings whose served line has a model dir, and every core this process may use."""
    cores = tuple(sorted(os.sched_getaffinity(0)))
    edge = EdgeSettings(
        models_dir=tmp_path,
        video_cores=cores,
        tracking_cores=cores,
        video_socket=tmp_path / "no-mediamtx.sock",
        page_port=0,
    )
    for line in (edge.served_line, edge.fallback_line):
        track_view.model_dir(edge, line).mkdir(parents=True)
    settings = Settings(edge=edge)
    monkeypatch.setattr(track_view, "get_settings", lambda: settings)
    monkeypatch.setattr(track_view.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")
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


def test_without_degradation_a_camera_that_stops_ends_the_run_with_a_logged_error(
    settings, monkeypatch, caplog
) -> None:
    settings.edge.degradation.on = False
    code = "import sys; sys.stdout.buffer.write(bytes(1280 * 1080))"  # one frame, then exit
    monkeypatch.setattr(track_view, "camera_command", lambda edge: [sys.executable, "-c", code])
    monkeypatch.setattr(track_view, "Tracking", lambda *args: StubTracking())
    with caplog.at_level("ERROR"):
        assert track_view.main([]) == 1
    assert "stopped" in caplog.text


def test_a_run_writes_the_shown_record_settings_name(settings, monkeypatch, tmp_path) -> None:
    settings.edge.shown_record = tmp_path / "shown" / "camera-check.jsonl"
    settings.edge.degradation.on = False  # the camera's exit then ends the run
    code = "import sys; sys.stdout.buffer.write(bytes(2 * 1280 * 1080))"  # two frames, then exit
    monkeypatch.setattr(track_view, "camera_command", lambda edge: [sys.executable, "-c", code])
    monkeypatch.setattr(track_view, "Tracking", lambda *args: StubTracking())
    monkeypatch.setattr(track_view, "Encoder", lambda *args: Sink())
    assert track_view.main([]) == 1
    shown = edge_record.read_shown(settings.edge.shown_record.read_text())
    assert [(s.frame, s.level, s.drawn) for s in shown] == [("0", 2, None), ("1", 2, None)]


def test_a_taken_page_port_is_a_startup_error_naming_the_service(settings, caplog) -> None:
    with socket.socket() as taken:
        taken.bind(("0.0.0.0", 0))
        settings.edge.page_port = taken.getsockname()[1]
        with caplog.at_level("ERROR"):
            assert track_view.main([]) == 2
    assert "systemctl stop mlops-cv-edge" in caplog.text


def test_an_existing_shown_record_is_never_overwritten(settings, tmp_path, caplog) -> None:
    """A restart must not truncate the record of the run before it."""
    record = settings.edge.shown_record = tmp_path / "replay-check.jsonl"
    record.write_text("kept\n")
    with caplog.at_level("ERROR"):
        assert track_view.main([]) == 2
    assert str(record) in caplog.text and "EDGE__SHOWN_RECORD" in caplog.text
    assert record.read_text() == "kept\n"


def test_degradation_needs_the_fallback_line_s_model(settings, caplog) -> None:
    track_view.model_dir(settings.edge, settings.edge.fallback_line).rmdir()
    with caplog.at_level("ERROR"):
        assert track_view.main([]) == 2
    assert "yolo26n-320" in caplog.text and "--pull-only" in caplog.text


def test_without_degradation_only_the_served_line_is_loaded(settings, monkeypatch) -> None:
    settings.edge.degradation.on = False
    track_view.model_dir(settings.edge, settings.edge.fallback_line).rmdir()
    code = "import sys; sys.stdout.buffer.write(bytes(1280 * 1080))"
    monkeypatch.setattr(track_view, "camera_command", lambda edge: [sys.executable, "-c", code])
    lines = []
    monkeypatch.setattr(
        track_view, "Tracking", lambda ctx, shape, each, *rest: lines.append(each) or StubTracking()
    )
    assert track_view.main([]) == 1
    assert [[name for name, _ in each] for each in lines] == [["yolo26n@640"]]


def test_main_refuses_to_start_without_ffmpeg(settings, monkeypatch, caplog) -> None:
    monkeypatch.setattr(track_view.shutil, "which", lambda cmd: None)
    with caplog.at_level("ERROR"):
        assert track_view.main([]) == 2
    assert "ffmpeg" in caplog.text and "yocto/README.md" in caplog.text
