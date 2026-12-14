"""Frame sources: the camera's rpicam-vid pipe and replay files, one I420 frame at a time."""

from __future__ import annotations

import sys
import time

import numpy as np
import pytest

from mlops_cv.config.settings import EdgeDegradationSettings, EdgeSettings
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


def test_a_read_gives_up_at_its_deadline_and_keeps_the_part_read() -> None:
    half = 48 * 64 // 2
    code = (
        "import sys, time\n"
        f"sys.stdout.buffer.write(bytes([0]) * {3 * half}); sys.stdout.buffer.flush()\n"
        "time.sleep(0.3)\n"
        f"sys.stdout.buffer.write(bytes([1]) * {half}); sys.stdout.buffer.flush()\n"
        "time.sleep(60)"
    )
    run = sources._Run([sys.executable, "-c", code], 2 * half)
    try:
        assert run.read(None) == bytes(2 * half)
        assert run.read(time.monotonic() + 0.05) is None
        assert run.read(None) == bytes(half) + bytes([1]) * half
    finally:
        run.close(kill=True)


class FakeTime:
    """``sources``' clock: still unless a fake read waits or the camera sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.now += s


class FakeRun:
    """One camera start: frames due at ``frames`` (s), then an exit at ``exit_at`` or a stall."""

    def __init__(
        self, clock: FakeTime, frames: list[float], exit_at: float | None, fill: int
    ) -> None:
        self.clock, self.frames, self.exit_at, self.fill = clock, frames, exit_at, fill

    def read(self, deadline: float | None) -> bytearray | None:
        due = self.frames[0] if self.frames else self.exit_at
        if due is None or (deadline is not None and due > deadline):
            assert deadline is not None, "a read that never returns"
            self.clock.now = max(self.clock.now, deadline)
            return None
        self.clock.now = max(self.clock.now, due)
        if not self.frames:
            raise EOFError("exited")
        self.frames.pop(0)
        return bytearray([self.fill]) * (48 * 64)

    def close(self, kill: bool = False) -> None:
        pass


@pytest.fixture
def fake(monkeypatch):
    """A fake clock, and camera starts that follow ``fake.plans``: (frame offsets, exit offset)."""
    clock = FakeTime()
    clock.plans, clock.starts = [], []

    def start(command: list[str], n: int) -> FakeRun:
        frames, exit_at = clock.plans[len(clock.starts)]
        t, fill = clock.now, len(clock.starts)
        clock.starts.append(t)
        return FakeRun(
            clock, [t + f for f in frames], None if exit_at is None else t + exit_at, fill
        )

    monkeypatch.setattr(sources, "time", clock)
    monkeypatch.setattr(sources, "_Run", start)
    return clock


LOST = np.full(SHAPE, 7, np.uint8)
FPS = 8  # lost frames every 0.125 s: exact in binary


def until_real(frames, after: int) -> list:
    """Frames up to the first real one after index ``after``."""
    got = []
    for frame in frames:
        got.append(frame)
        if frame.index > after and not frame.lost:
            return got
    raise AssertionError


def test_a_stalled_camera_shows_lost_frames_until_a_restart_sends_one(fake) -> None:
    fake.plans = [([0, 0.125], None), ([0.3125], None)]
    got = until_real(sources.camera(["cam"], SIZE, LOST, FPS), 1)
    real, lost, back = got[:2], got[2:-1], got[-1]
    assert [f.lost for f in real] == [False, False] and not back.lost
    assert all(f.lost and f.i420 is LOST for f in lost)
    assert [f.arrival for f in lost] == [0.625, 0.75, 0.875]  # 0.5 s without a frame, at 8 fps
    assert fake.starts == [0, 0.625]  # restarted once lost
    assert back.arrival == 0.9375 and (back.i420 == 1).all()  # the second start's frame
    assert [f.index for f in got] == list(range(len(got)))  # one count across restarts
    assert [f.name for f in got] == [str(f.index) for f in got]


def test_an_exited_camera_is_lost_at_once_and_restarted_every_period(fake) -> None:
    fake.plans = [([0], 0.125), ([], 0), ([0.25], None)]
    got = until_real(sources.camera(["cam"], SIZE, LOST, FPS), 0)
    lost, back = got[1:-1], got[-1]
    assert [f.arrival for f in lost] == [0.125 * k for k in range(1, 19)]
    assert fake.starts == [0, 0.125, 2.125]  # the second start sent nothing
    assert back.arrival == 2.375 and (back.i420 == 2).all()


def test_the_lost_deadline_starts_when_the_wait_starts(fake) -> None:
    """A frame loop away longer than 0.5 s (an encoder restart) doesn't lose a live camera."""
    fake.plans = [([0, 0.75], None)]
    frames = sources.camera(["cam"], SIZE, LOST, FPS)
    next(frames)
    fake.now += 0.6
    second = next(frames)
    assert not second.lost and second.arrival == 0.75


def test_the_lost_timings_are_settings(fake) -> None:
    fake.plans = [([0], None), ([], 0), ([0.5], None)]
    timing = EdgeDegradationSettings(lost_s=0.25, restart_s=4.0)
    got = until_real(sources.camera(["cam"], SIZE, LOST, FPS, timing), 0)
    assert got[1].arrival == 0.25 and got[-1].arrival == 4.75
    assert fake.starts == [0, 0.25, 4.25]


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
