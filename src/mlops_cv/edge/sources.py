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
    i420: np.ndarray
    index: int
    name: str
    stamp: float  # the tracker's clock: index / fps on replay, so a late frame keeps its time
    arrival: float


def i420_shape(size: tuple[int, int]) -> tuple[int, int]:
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
                if not index:
                    raise StartupError(
                        f"{command[0]} gave no frame (its error is above) — `systemctl stop "
                        "mlops-cv-edge` if it runs, else `rpicam-hello --list-cameras`"
                    )
                raise EOFError(f"{command[0]} stopped (exit {proc.poll()})")
            i420 = np.frombuffer(buf, np.uint8).reshape(shape)
            yield Frame(i420, index, str(index), stamp, stamp)
    finally:
        proc.terminate()
        proc.wait()
        proc.stdout.close()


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
