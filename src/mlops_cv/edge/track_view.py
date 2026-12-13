"""Live tracking on the edge device: a video process (core 0) and a tracking process (cores 1-3)."""

from __future__ import annotations

import argparse
import contextlib
import functools
import logging
import multiprocessing
import os
import signal
import sys
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from multiprocessing import shared_memory
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnContext, SpawnProcess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from mlops_cv.config import get_settings
from mlops_cv.config.settings import EdgeSettings, EdgeTrackerSettings, ModelLine
from mlops_cv.edge.bench import pull_model
from mlops_cv.edge.runtime import NcnnDetector
from mlops_cv.edge.sources import (
    Frame,
    camera,
    camera_command,
    i420_shape,
    replay,
    replay_record,
)
from mlops_cv.edge.tracker import Detector, Tracker, track
from mlops_cv.optimize.artifacts import ncnn_dir_name
from mlops_cv.optimize.variants import EDGE, served_variant
from mlops_cv.startup import StartupError, exits_on_startup_error

logger = logging.getLogger(__name__)

HEADER = 16  # index and stamp, as float64
POLL_S = 0.002  # the tracking process's wait for a newer frame, when it outruns the source
RESPAWN_S = 1.0
LOG_S = 10.0


def pin(cores: tuple[int, ...]) -> None:
    """Pin every thread of this process: the affinity call alone pins only the calling one."""
    for tid in os.listdir("/proc/self/task"):  # threads started on import, e.g. OpenBLAS's
        os.sched_setaffinity(int(tid), cores)


@dataclass
class Slot:
    """One newest-frame slot in shared memory: the video process overwrites, tracking copies out."""

    shape: tuple[int, int]
    shm: shared_memory.SharedMemory
    lock: Any  # a spawn-context Lock: its acquire/release order the frame's bytes across cores

    @classmethod
    def create(cls, shape: tuple[int, int], ctx: SpawnContext) -> Slot:
        shm = shared_memory.SharedMemory(create=True, size=HEADER + shape[0] * shape[1])
        np.ndarray(2, np.float64, shm.buf)[:] = (-1, 0)
        return cls(shape, shm, ctx.Lock())

    def _views(self) -> tuple[np.ndarray, np.ndarray]:
        header = np.ndarray(2, np.float64, self.shm.buf)
        return header, np.ndarray(self.shape, np.uint8, self.shm.buf, HEADER)

    def put(self, frame: np.ndarray, index: int, stamp: float) -> None:
        """Overwrite the slot, or skip this frame while the reader copies: never blocks."""
        if not self.lock.acquire(block=False):
            return
        try:
            header, data = self._views()
            data[:] = frame
            header[:] = (index, stamp)
        finally:
            self.lock.release()

    def newest(self, after: int) -> tuple[np.ndarray, int, float] | None:
        """A copy of the slot's frame, its index and stamp; None unless newer than ``after``."""
        if not self.lock.acquire(timeout=POLL_S):  # a writer killed mid-write never releases it
            return None
        try:
            header, data = self._views()
            index, stamp = int(header[0]), float(header[1])
            return None if index <= after else (data.copy(), index, stamp)
        finally:
            self.lock.release()

    def unlink(self) -> None:
        self.shm.close()
        self.shm.unlink()


@dataclass(frozen=True, slots=True)
class Tracks:
    """One processed frame's confirmed tracks, as the tracking process sends them."""

    index: int
    stamp: float
    rows: np.ndarray  # (m, 7) x1 y1 x2 y2 conf cls track_id, frame pixels
    ms: dict[str, float]
    line: str


def tracking_loop(
    slot: Slot,
    conn: Connection,
    line: str,
    load_detector: Callable[[], Detector],
    settings: EdgeTrackerSettings,
    cores: tuple[int, ...],
) -> None:
    """The tracking process: the slot's newest frame -> its tracks, sent to the video process."""
    pin(cores)  # threads started on import; ncnn's start later and inherit it
    cv2.setNumThreads(len(cores))
    detector = load_detector()
    tracker = Tracker(settings)
    last = -1
    while True:
        got = slot.newest(after=last)
        if got is None:
            if not multiprocessing.parent_process().is_alive():  # type: ignore[union-attr]
                return  # a killed video process feeds no more frames
            time.sleep(POLL_S)
            continue
        frame, last, stamp = got
        rows, ms = track(detector, tracker, frame, stamp, cv2.COLOR_YUV2RGB_I420)
        conn.send(Tracks(last, stamp, rows, ms, line))


class Tracking:
    """The tracking process as the video process runs it: fed, read, and respawned when it dies."""

    def __init__(
        self,
        ctx: SpawnContext,
        shape: tuple[int, int],
        line: ModelLine,
        load_detector: Callable[[], Detector],
        settings: EdgeTrackerSettings,
        cores: tuple[int, ...],
    ) -> None:
        self.ctx, self.shape, self.line = ctx, shape, line
        self.load_detector, self.settings, self.cores = load_detector, settings, cores
        self.process: SpawnProcess | None = None
        self.newest: Tracks | None = None  # None from a death until the new process's first tracks
        self.respawn_at = 0.0
        self._start()

    def _start(self) -> None:
        self.slot = Slot.create(self.shape, self.ctx)
        self.conn, child = self.ctx.Pipe(duplex=False)
        args = (self.slot, child, str(self.line), self.load_detector, self.settings, self.cores)
        self.process = self.ctx.Process(target=tracking_loop, args=args, daemon=True)
        self.process.start()
        assert self.process.pid is not None
        os.sched_setaffinity(self.process.pid, self.cores)  # its imports stay off the video core
        child.close()  # the child's end only: its death then reads as EOF here

    def _end(self) -> None:
        assert self.process is not None
        self.process.kill()
        self.process.join()
        self.conn.close()
        self.slot.unlink()
        self.process = None
        self.newest = None

    def put(self, frame: np.ndarray, index: int, stamp: float) -> None:
        if self.process:
            self.slot.put(frame, index, stamp)

    def poll(self) -> list[Tracks]:
        """Every message since the last poll, oldest first; respawns a dead process after 1 s."""
        got: list[Tracks] = []
        if self.process:
            try:
                while self.conn.poll():
                    got.append(self.conn.recv())
            except EOFError:
                pass
            self.newest = got[-1] if got else self.newest
            if (code := self.process.exitcode) is not None:
                logger.warning(f"tracking process exited ({code}), respawn in {RESPAWN_S} s")
                self._end()
                self.respawn_at = time.monotonic() + RESPAWN_S
        elif time.monotonic() >= self.respawn_at:
            self._start()
        return got

    def stop(self) -> None:
        if self.process:
            self._end()


def model_dir(edge: EdgeSettings, line: ModelLine) -> Path:
    variant = served_variant(EDGE, line.imgsz)
    return edge.models_dir / f"{line.model}-{line.imgsz}" / ncnn_dir_name(variant)


def run(frames: Generator[Frame], tracking: Tracking, fps: float) -> None:
    n = updates = drops = 0
    start = prev = gap = 0.0
    for frame in frames:
        now = frame.arrival
        if not n:
            start = prev = now
        tracking.put(frame.i420, frame.index, frame.stamp)
        updates += len(tracking.poll())
        step = now - prev
        if step > 1.5 / fps:
            drops += round(step * fps) - 1
        n, gap, prev = n + 1, max(gap, step), now
        if now - start >= LOG_S:
            newest = tracking.newest
            ms = " ".join(f"{k} {v:.1f}" for k, v in newest.ms.items()) if newest else "-"
            logger.info(
                f"{(n - 1) / (now - start):.2f} frames/s, {drops} dropped "
                f"(max gap {1000 * gap:.0f} ms), {updates / (now - start):.2f} tracks/s "
                f"(ms: {ms}){'' if newest else ', tracking down'}"
            )
            n, updates, drops, gap, start = 1, 0, 0, 0.0, now


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", metavar="SEQUENCE", help="replay this file (default: the camera)")
    p.add_argument("--pull-only", action="store_true", help="pull both lines' models, exit")
    return p


@exits_on_startup_error
def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(message)s")
    args = build_parser().parse_args(argv)
    edge, line = settings.edge, settings.edge.served_line
    if args.pull_only:
        for each in settings.lines(EDGE):
            print(pull_model(None, dst=model_dir(edge, each).parent, line=each))
        return 0
    model = model_dir(edge, line)
    if not model.is_dir():
        pull = "python3 -m mlops_cv.edge.track_view --pull-only"
        raise StartupError(f"no model at {model} — run `{pull}`")
    if missing := set(edge.video_cores + edge.tracking_cores) - os.sched_getaffinity(0):
        raise StartupError(f"cores {sorted(missing)} unavailable — set EDGE__*_CORES")
    pin(edge.video_cores)  # rpicam-vid inherits it
    cv2.setNumThreads(len(edge.video_cores))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # systemd's stop runs the clean-up
    if args.replay:
        record = replay_record(edge.replay_dir, args.replay, edge.frame_size)
        frames, fps = replay(edge.replay_dir, record), record.fps
    else:
        frames, fps = camera(camera_command(edge), edge.frame_size), edge.camera_fps
    tracking = Tracking(
        multiprocessing.get_context("spawn"),
        i420_shape(edge.frame_size),
        line,
        functools.partial(NcnnDetector, model, line.imgsz, len(edge.tracking_cores)),
        edge.tracker,
        edge.tracking_cores,
    )
    logger.info(f"tracking {line} on {args.replay or 'the camera'}")
    try:
        with contextlib.closing(frames):
            run(frames, tracking, fps)
    except EOFError as exc:
        logger.error(f"{exc} — exiting; systemd restarts the service")
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        tracking.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
