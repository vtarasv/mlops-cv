"""Frame sources: the camera (an rpicam-vid pipe) and replay files, as raw I420 frames."""

from __future__ import annotations

import io
import itertools
import logging
import select
import subprocess
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mlops_cv.config.settings import EdgeSettings
from mlops_cv.edge.replay import ReplayFile, record_path, yuv_path
from mlops_cv.startup import StartupError

logger = logging.getLogger(__name__)

LOST_S = 0.5  # a camera without a frame for this long is lost
RESTART_S = 2.0  # a lost camera's restart period


@dataclass(frozen=True, slots=True)
class Frame:
    i420: np.ndarray
    index: int
    name: str
    stamp: float  # the tracker's clock: index / fps on replay, so a late frame keeps its time
    arrival: float
    lost: bool = False  # a generated "CAMERA LOST" frame, not the camera's


def i420_shape(size: tuple[int, int]) -> tuple[int, int]:
    return size[1] * 3 // 2, size[0]


def camera_command(edge: EdgeSettings) -> list[str]:
    width, height = edge.frame_size
    return [
        *("rpicam-vid", "-t", "0", "-n", "--codec", "yuv420"),
        *("--width", str(width), "--height", str(height), "--mode", edge.camera_mode),
        *("--framerate", str(edge.camera_fps), "--flush", "-o", "-"),
    ]


class _Run:
    """One run of the camera command: its stdout read a frame at a time, each with a deadline."""

    def __init__(self, command: list[str], n: int) -> None:
        try:
            # Own session: a terminal Ctrl-C stops Python, which then stops the child.
            self.proc = subprocess.Popen(
                command, stdout=subprocess.PIPE, bufsize=0, start_new_session=True
            )
        except FileNotFoundError:
            raise StartupError(
                f"{command[0]} not found — flash the edge image (yocto/README.md)"
            ) from None
        self.buf, self.got = bytearray(n), 0

    def read(self, deadline: float | None) -> bytearray | None:
        """The next frame's bytes; None at ``deadline``, keeping a part read; EOFError at exit."""
        out = self.proc.stdout
        assert isinstance(out, io.FileIO)
        view = memoryview(self.buf)
        while self.got < len(self.buf):
            wait = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not select.select([out], [], [], wait)[0]:
                return None
            if not (k := out.readinto(view[self.got :])):
                raise EOFError(f"{self.proc.args[0]} stopped (exit {self.proc.poll()})")  # type: ignore[index]
            self.got += k
        frame, self.buf, self.got = self.buf, bytearray(len(self.buf)), 0
        return frame

    def close(self, kill: bool = False) -> None:
        self.proc.kill() if kill else self.proc.terminate()  # a stalled camera may ignore SIGTERM
        self.proc.wait()
        self.proc.stdout.close()  # type: ignore[union-attr]


def camera(
    command: list[str], size: tuple[int, int], lost: np.ndarray | None = None, fps: float = 30
) -> Generator[Frame]:
    """Frames off ``command``'s stdout, stamped as each one's last byte arrives.

    With ``lost``: a camera that exits or sends no frame for 0.5 s is lost (L3): ``lost`` is
    yielded at ``fps`` and the command restarted every 2 s, until a real frame arrives.
    Without, an exit ends the frames with EOFError.
    """
    if size[0] % 64:  # rpicam-vid pads the I420 stride otherwise
        raise StartupError(f"frame width {size[0]} isn't a multiple of 64 — set EDGE__FRAME_SIZE")
    shape = i420_shape(size)
    run, count = _Run(command, shape[0] * shape[1]), itertools.count()
    alive, last, lost_at, show_at, restart_at = True, None, None, 0.0, 0.0
    try:
        while True:
            if lost_at is not None:
                deadline = show_at
            else:
                deadline = None if lost is None or last is None else last + LOST_S
            buf = None
            try:
                if alive:
                    buf = run.read(deadline)
                else:  # an exited camera waits for its restart
                    time.sleep(max(0.0, show_at - time.monotonic()))
            except EOFError:
                if last is None:
                    raise StartupError(
                        f"{command[0]} gave no frame (its error is above) — `systemctl stop "
                        "mlops-cv-edge` if it runs, else `rpicam-hello --list-cameras`"
                    ) from None
                if lost is None:
                    raise
                alive = False
            now = time.monotonic()
            if buf is not None:
                if lost_at is not None:
                    logger.info(f"{command[0]} back after {now - lost_at:.2f} s")
                last, lost_at, i = now, None, next(count)
                yield Frame(np.frombuffer(buf, np.uint8).reshape(shape), i, str(i), now, now)
                continue
            assert lost is not None
            if lost_at is None:
                logger.warning(f"{command[0]} lost: {'exited' if not alive else 'no frame'}")
                lost_at = show_at = restart_at = now
            if now >= restart_at:
                run.close(kill=True)
                run, alive, restart_at = _Run(command, shape[0] * shape[1]), True, now + RESTART_S
            if now >= show_at:
                i = next(count)
                yield Frame(lost, i, str(i), now, now, lost=True)
                show_at = max(show_at + 1 / fps, now)
    finally:
        run.close()


def replay_record(replay_dir: Path, sequence: str, size: tuple[int, int]) -> ReplayFile:
    """``sequence``'s replay record, checked against its file and the frame size."""
    path, yuv = record_path(replay_dir, sequence), yuv_path(replay_dir, sequence)
    if not path.exists():
        raise StartupError(f"no replay file {path} — run `python3 -m mlops_cv.edge.replay`")
    record = ReplayFile.model_validate_json(path.read_text())
    if (record.width, record.height) != size:
        raise StartupError(
            f"{path} is {record.width}x{record.height}, frames are {size[0]}x{size[1]} — "
            "rerun `python3 -m mlops_cv.edge.replay`"
        )
    rows, width = i420_shape(size)
    if yuv.stat().st_size != len(record.frames) * rows * width:
        raise StartupError(
            f"{yuv} isn't its record's frames — rerun `python3 -m mlops_cv.edge.replay`"
        )
    return record


def replay(replay_dir: Path, record: ReplayFile) -> Generator[Frame]:
    """A replay file's frames, paced at its fps from the first."""
    shape = i420_shape((record.width, record.height))
    start = time.monotonic()
    with yuv_path(replay_dir, record.sequence).open("rb") as f:
        for index, name in enumerate(record.frames):
            buf = f.read(shape[0] * shape[1])
            time.sleep(max(0.0, start + index / record.fps - time.monotonic()))
            i420 = np.frombuffer(buf, np.uint8).reshape(shape)
            yield Frame(i420, index, name, index / record.fps, time.monotonic())
