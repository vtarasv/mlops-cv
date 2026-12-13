"""Replay files: each test sequence as one raw I420 file at the camera's frame size, read like it.

Beside each ``<sequence>.yuv`` (frames back to back, ``width * height * 3 / 2`` bytes each) a
``<sequence>.json`` records the frame rate, the frame names and the resize from the source frames,
so ground truth maps into the replay frame by ``x * width / source_width`` (and likewise for y).
Run on the device: ``python -m mlops_cv.edge.replay``.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

from mlops_cv.config import get_settings
from mlops_cv.data.subset import frame_name
from mlops_cv.data.visdrone_vid import FPS, sequences_dir
from mlops_cv.startup import StartupError, exits_on_startup_error

logger = logging.getLogger(__name__)

SPLIT = "test"


class ReplayFile(BaseModel):
    """What one replay file holds; the sidecar beside it."""

    sequence: str
    fps: float
    width: int
    height: int
    source_width: int  # the JPEGs, resized (not letterboxed) into width x height
    source_height: int
    frames: list[str]  # frame file names, in file order


def yuv_path(replay_dir: Path, sequence: str) -> Path:
    return replay_dir / f"{sequence}.yuv"


def record_path(replay_dir: Path, sequence: str) -> Path:
    return replay_dir / f"{sequence}.json"


def convert(seq_dir: Path, replay_dir: Path, size: tuple[int, int]) -> ReplayFile:
    """One sequence's JPEGs -> ``<sequence>.yuv`` at ``size`` (width, height) + its record."""
    files = sorted(seq_dir.glob("*.jpg"))
    source_shapes = set()

    def i420(path: Path) -> np.ndarray:
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"cannot decode {path}")
        source_shapes.add(bgr.shape[:2])
        return cv2.cvtColor(
            cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2YUV_I420
        )

    replay_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool, yuv_path(replay_dir, seq_dir.name).open("wb") as f:
        for frame in pool.map(i420, files):
            f.write(frame.tobytes())
    ((source_height, source_width),) = source_shapes  # one size per sequence
    record = ReplayFile(
        sequence=seq_dir.name,
        fps=FPS,
        width=size[0],
        height=size[1],
        source_width=source_width,
        source_height=source_height,
        frames=[f"{frame_name(seq_dir.name, int(p.stem))}.jpg" for p in files],
    )
    record_path(replay_dir, seq_dir.name).write_text(record.model_dump_json())  # last: complete
    return record


@exits_on_startup_error
def main() -> int:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(message)s")
    root = sequences_dir(settings.data.raw_dir, SPLIT)
    sequences = sorted(p for p in root.glob("*") if p.is_dir())
    if not sequences:
        raise StartupError(
            f"no {SPLIT} sequences in {root} (DATA__RAW_DIR) — rsync them from the desktop, "
            "see 'Set up the Pi' in docs/edge.md"
        )
    for seq in sequences:
        record = convert(seq, settings.edge.replay_dir, settings.edge.frame_size)
        logger.info(f"{seq.name}: {len(record.frames)} frames -> {settings.edge.replay_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
