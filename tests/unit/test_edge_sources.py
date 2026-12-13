"""Frame sources: the camera's rpicam-vid pipe and replay files, one I420 frame at a time."""

from __future__ import annotations

import sys
import time

import numpy as np
import pytest

from mlops_cv.config.settings import EdgeSettings
from mlops_cv.edge import replay, sources
from mlops_cv.startup import StartupError

SIZE = (64, 32)
SHAPE = (48, 64)
SEQ = "uav0000009_03358_v"


def test_the_camera_command_is_the_measured_one() -> None:
    """--flush: without it each frame waits a frame in rpicam-vid's stdio buffer."""
    cmd = sources.camera_command(EdgeSettings())
    assert cmd[0] == "rpicam-vid"
    flags = " ".join(cmd)
    for flag in (
        "--codec yuv420",
        "--width 1280",
        "--height 720",
        "--mode 1920:1080:10",
        "--framerate 30",
        "--flush",
        "-o -",
    ):
        assert flag in flags


def fake_camera(frames: int) -> list[str]:
    """A command writing ``frames`` I420 64 x 32 frames, frame i filled with i, then exiting."""
    code = f"import sys\nfor i in range({frames}): sys.stdout.buffer.write(bytes([i]) * {48 * 64})"
    return [sys.executable, "-c", code]


def test_the_camera_yields_numbered_frames_stamped_on_arrival() -> None:
    before = time.monotonic()
    frames = sources.camera(fake_camera(3), SIZE)
    got = [next(frames) for _ in range(3)]
    assert [f.index for f in got] == [0, 1, 2]
    assert [f.name for f in got] == ["0", "1", "2"]
    assert all(f.i420.shape == SHAPE and (f.i420 == f.index).all() for f in got)
    stamps = [f.stamp for f in got]
    assert before <= stamps[0] <= stamps[1] <= stamps[2] <= time.monotonic()
    assert [f.arrival for f in got] == stamps
    with pytest.raises(EOFError):
        next(frames)


def test_a_camera_that_delivers_no_frame_fails_startup() -> None:
    with pytest.raises(StartupError, match="systemctl stop mlops-cv-edge.*rpicam-hello"):
        next(sources.camera(fake_camera(0), SIZE))


def restarting_camera(counter, plan: list[tuple[int, bool]]) -> list[str]:
    """Its n-th start writes ``plan[n]``'s frames filled with n, then stalls or exits."""
    code = f"""
import pathlib, sys, time
p = pathlib.Path({str(counter)!r})
n = int(p.read_text()) if p.exists() else 0
p.write_text(str(n + 1))
frames, stall = {plan!r}[min(n, {len(plan) - 1})]
for _ in range(frames):
    sys.stdout.buffer.write(bytes([n]) * {48 * 64})
    sys.stdout.buffer.flush()
if stall:
    time.sleep(60)
"""
    return [sys.executable, "-c", code]


LOST = np.full(SHAPE, 7, np.uint8)


@pytest.fixture
def quick(monkeypatch):
    """The lost-camera timings shrunk: lost after 0.2 s without a frame, restarted every 0.5 s."""
    monkeypatch.setattr(sources, "LOST_S", 0.2)
    monkeypatch.setattr(sources, "RESTART_S", 0.5)


def until_real(frames, after: int) -> list:
    """Frames up to the first real one after index ``after``."""
    got = []
    for frame in frames:
        got.append(frame)
        if frame.index > after and not frame.lost:
            return got
    raise AssertionError


def test_a_stalled_camera_shows_lost_frames_until_a_restart_sends_one(quick, tmp_path) -> None:
    command = restarting_camera(tmp_path / "starts", [(2, True), (5, True)])
    frames = sources.camera(command, SIZE, lost=LOST, fps=50)
    try:
        got = until_real(frames, 1)
    finally:
        frames.close()
    real, lost, back = got[:2], got[2:-1], got[-1]
    assert [f.lost for f in real] == [False, False] and not back.lost
    assert all(f.lost and f.i420 is LOST for f in lost) and lost
    assert lost[0].arrival - real[-1].arrival == pytest.approx(0.2, abs=0.05)
    assert all(0.01 <= b.arrival - a.arrival <= 0.04 for a, b in zip(lost, lost[1:], strict=False))
    assert (back.i420 == 1).all()  # the second start's frame
    assert [f.index for f in got] == list(range(len(got)))  # one count across restarts
    assert [f.name for f in got] == [str(f.index) for f in got]


def test_a_camera_that_exits_is_lost_at_once_and_restarted_every_period(quick, tmp_path) -> None:
    command = restarting_camera(tmp_path / "starts", [(1, False), (0, False), (5, True)])
    frames = sources.camera(command, SIZE, lost=LOST, fps=50)
    try:
        got = until_real(frames, 0)
    finally:
        frames.close()
    first, lost, back = got[0], got[1:-1], got[-1]
    assert lost[0].arrival - first.arrival < 0.1
    assert back.arrival - lost[0].arrival >= 0.5  # the second start sent nothing
    assert (back.i420 == 2).all()
    assert (tmp_path / "starts").read_text() == "3"


def write_replay(replay_dir, n: int, fps: float) -> None:
    replay_dir.mkdir()
    data = b"".join(bytes([i]) * (48 * 64) for i in range(n))
    replay.yuv_path(replay_dir, SEQ).write_bytes(data)
    record = replay.ReplayFile(
        sequence=SEQ,
        fps=fps,
        width=64,
        height=32,
        source_width=128,
        source_height=64,
        frames=[f"{SEQ}_{i:07d}.jpg" for i in range(1, n + 1)],
    )
    replay.record_path(replay_dir, SEQ).write_text(record.model_dump_json())


def test_replay_paces_frames_at_the_sequence_fps_stamped_index_over_fps(tmp_path) -> None:
    fps = 50.0
    write_replay(tmp_path / "replay", 5, fps)
    start = time.monotonic()
    arrivals, got = [], []
    record = sources.replay_record(tmp_path / "replay", SEQ, SIZE)
    for frame in sources.replay(tmp_path / "replay", record):
        arrivals.append(time.monotonic() - start)
        got.append(frame)
    assert [f.stamp for f in got] == [i / fps for i in range(5)]
    assert all(
        start + i / fps <= f.arrival <= start + a
        for i, (f, a) in enumerate(zip(got, arrivals, strict=True))
    )
    assert [f.name for f in got] == [f"{SEQ}_{i:07d}.jpg" for i in range(1, 6)]
    assert all((f.i420 == f.index).all() for f in got)
    assert all(t >= i / fps for i, t in enumerate(arrivals))  # never early
    assert arrivals[-1] < 4 / fps + 0.05  # and not behind


def test_a_replay_at_another_frame_size_fails_startup(tmp_path) -> None:
    write_replay(tmp_path / "replay", 1, 30.0)
    with pytest.raises(StartupError, match="mlops_cv.edge.replay"):
        sources.replay_record(tmp_path / "replay", SEQ, (1280, 720))


def test_a_replay_file_short_of_its_frames_fails_startup(tmp_path) -> None:
    write_replay(tmp_path / "replay", 2, 30.0)
    yuv = replay.yuv_path(tmp_path / "replay", SEQ)
    yuv.write_bytes(yuv.read_bytes()[:-1])
    with pytest.raises(StartupError, match=f"{SEQ}.yuv"):
        sources.replay_record(tmp_path / "replay", SEQ, SIZE)
