"""Frame sources: the camera (an rpicam-vid pipe) and replay files, as raw I420 frames."""

from __future__ import annotations

import itertools
import subprocess
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mlops_cv.config.settings import EdgeSettings
from mlops_cv.edge.replay import ReplayFile, record_path, yuv_path
from mlops_cv.startup import StartupError


@dataclass(frozen=True, slots=True)
class Frame:
    i420: np.ndarray  # (height * 3 / 2, width) uint8
    index: int
    name: str  # replay: the frame file name; camera: the frame number
    stamp: float  # s: camera arrival on the monotonic clock; replay index / fps


def i420_shape(size: tuple[int, int]) -> tuple[int, int]:
    """The ``(rows, width)`` of one I420 frame of ``size`` (width, height)."""
    return size[1] * 3 // 2, size[0]


def camera_command(edge: EdgeSettings) -> list[str]:
    width, height = edge.frame_size
    return [
        *("rpicam-vid", "-t", "0", "-n", "--codec", "yuv420"),
        *("--width", str(width), "--height", str(height), "--mode", edge.camera_mode),
        *("--framerate", str(edge.camera_fps), "--flush", "-o", "-"),
    ]


def camera(command: list[str], size: tuple[int, int]) -> Generator[Frame]:
    """Frames off ``command``'s stdout, stamped as each one's last byte arrives."""
    if size[0] % 64:  # rpicam-vid pads the I420 stride otherwise
        raise StartupError(f"frame width {size[0]} isn't a multiple of 64 — set EDGE__FRAME_SIZE")
    shape = i420_shape(size)
    n = shape[0] * shape[1]
    try:
        # Own session: a terminal Ctrl-C stops Python, which then stops the child.
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, start_new_session=True)
    except FileNotFoundError:
        raise StartupError(
            f"{command[0]} not found — flash the edge image (yocto/README.md)"
        ) from None
    assert proc.stdout is not None
    try:
        for index in itertools.count():
            buf = proc.stdout.read(n)
            stamp = time.monotonic()
            if len(buf) < n:
                if not index:  # rpicam-vid exits before its first frame when no camera is attached
                    raise StartupError("no camera — check the cable: `rpicam-hello --list-cameras`")
                raise EOFError(f"{command[0]} stopped (exit {proc.poll()})")
            yield Frame(np.frombuffer(buf, np.uint8).reshape(shape), index, str(index), stamp)
    finally:
        proc.terminate()
        proc.wait()
        proc.stdout.close()


def replay(replay_dir: Path, sequence: str, size: tuple[int, int]) -> Generator[Frame]:
    """A replay file's frames, paced at its fps from the first, stamped index / fps."""
    path = record_path(replay_dir, sequence)
    if not path.exists():
        raise StartupError(f"no replay file {path} — run `python3 -m mlops_cv.edge.replay`")
    record = ReplayFile.model_validate_json(path.read_text())
    if (record.width, record.height) != size:
        raise StartupError(
            f"{path} is {record.width}x{record.height}, frames are {size[0]}x{size[1]} — "
            "rerun `python3 -m mlops_cv.edge.replay`"
        )
    shape = i420_shape(size)
    start = time.monotonic()
    with yuv_path(replay_dir, sequence).open("rb") as f:
        for index, name in enumerate(record.frames):
            buf = f.read(shape[0] * shape[1])
            time.sleep(max(0.0, start + index / record.fps - time.monotonic()))
            yield Frame(
                np.frombuffer(buf, np.uint8).reshape(shape), index, name, index / record.fps
            )
