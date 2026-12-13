"""Live tracking on the edge device: a video process (core 0) and a tracking process (cores 1-3)."""

from __future__ import annotations

import argparse
import contextlib
import functools
import logging
import multiprocessing
import os
import shutil
import signal
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator
from ctypes import c_int
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnContext, SpawnProcess
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np

from mlops_cv.config import get_settings
from mlops_cv.config.settings import (
    EdgeDegradationSettings,
    EdgeSettings,
    EdgeTrackerSettings,
    ModelLine,
)
from mlops_cv.data.convert_visdrone_vid import YOLO_NAMES
from mlops_cv.edge.bench import pull_model, temperature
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
from mlops_cv.edge.video import Encoder, Page, Status, encoder_command, lost_frame, overlay
from mlops_cv.optimize.artifacts import ncnn_dir_name
from mlops_cv.optimize.variants import EDGE, served_variant
from mlops_cv.startup import StartupError, exits_on_startup_error
from mlops_cv.tracking.edge_record import Level, ShownFrame, shown_line

logger = logging.getLogger(__name__)

HEADER = 16  # index and stamp, as float64
POLL_S = 0.002  # the tracking process's wait for a newer frame, when it outruns the source
RESPAWN_S = 1.0
LOG_S = 10.0
SEEN = 300  # frames remembered for naming the drawn one: tracks older than 10 s name none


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


Lines = tuple[tuple[str, Callable[[], Detector]], ...]  # each line and its detector's loader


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
    lines: Lines,
    use: c_int,
    settings: EdgeTrackerSettings,
    cores: tuple[int, ...],
) -> None:
    """The tracking process: the slot's newest frame -> its tracks, by ``lines[use]``'s detector."""
    pin(cores)  # threads started on import; ncnn's start later and inherit it
    cv2.setNumThreads(len(cores))
    detectors = [(line, load()) for line, load in lines]
    tracker = Tracker(settings)  # one for every line: a switch keeps the tracks
    last = -1
    while True:
        got = slot.newest(after=last)
        if got is None:
            if not multiprocessing.parent_process().is_alive():  # type: ignore[union-attr]
                return  # a killed video process feeds no more frames
            time.sleep(POLL_S)
            continue
        frame, last, stamp = got
        line, detector = detectors[use.value]
        rows, ms = track(detector, tracker, frame, stamp, cv2.COLOR_YUV2RGB_I420)
        conn.send(Tracks(last, stamp, rows, ms, line))


class Tracking:
    """The tracking process as the video process runs it: fed, read, and respawned when it dies."""

    def __init__(
        self,
        ctx: SpawnContext,
        shape: tuple[int, int],
        lines: Lines,
        settings: EdgeTrackerSettings,
        cores: tuple[int, ...],
    ) -> None:
        """``lines``: each line and its detector's loader; the first runs until ``use``."""
        self.ctx, self.shape, self.lines = ctx, shape, lines
        self.settings, self.cores = settings, cores
        self.chosen = ctx.RawValue(c_int, 0)  # an index into lines; outlives a respawn
        self.process: SpawnProcess | None = None
        self.newest: Tracks | None = None  # None from a death until the new process's first tracks
        self.respawn_at = 0.0
        self._start()

    def _start(self) -> None:
        self.slot = Slot.create(self.shape, self.ctx)
        self.conn, child = self.ctx.Pipe(duplex=False)
        args = (self.slot, child, self.lines, self.chosen, self.settings, self.cores)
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

    def use(self, line: str) -> None:
        """Run ``line``'s detector from the next frame the tracking process takes."""
        self.chosen.value = [name for name, _ in self.lines].index(line)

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


class Degradation:
    """L1's hysteresis on each track set's rate, the fallback's as the served line's predicted."""

    def __init__(self, settings: EdgeDegradationSettings, served: str, fallback: str) -> None:
        self.settings, self.served, self.fallback = settings, served, fallback
        self.reduced = False
        self.since: float | None = None  # since when every set says switch

    @property
    def line(self) -> str:
        return self.fallback if self.reduced else self.served

    def reset(self) -> None:
        """No rate now (L2, L3): the count starts over."""
        self.since = None

    def step(self, now: float, got: list[Tracks]) -> None:
        """Count this frame's track sets towards a switch, and switch once one holds long enough."""
        s = self.settings
        for tracks in got:
            hz = 1000 / sum(tracks.ms.values())
            if tracks.line == self.fallback:
                hz /= s.ratio
            if (hz >= s.up_hz) if self.reduced else (hz < s.down_hz):
                self.since = now if self.since is None else self.since
            else:
                self.since = None
        hold = s.up_s if self.reduced else s.down_s
        if self.since is not None and now - self.since >= hold:
            self.reduced, self.since = not self.reduced, None


@dataclass(frozen=True, slots=True)
class Drawn:
    """The processed frame whose tracks are drawn, as the shown record names it."""

    name: str | None = None
    arrival_s: float | None = None
    tracks: list[list[float]] = field(default_factory=list)
    line: str | None = None


def soc_temp() -> float | None:
    try:
        return temperature()
    except OSError:  # no thermal zone, e.g. off the Pi
        return None


class Showing:
    """What the video shows: set by the frame loop, read by the page's status thread."""

    def __init__(self) -> None:
        self.level = Level.TRACKING_DOWN
        self.newest: Tracks | None = None
        self.drawn = Drawn()
        self.frames = self.updates = 0  # frames into the encoder, track sets received
        self._since = time.monotonic(), 0, 0

    def status(self) -> Status:
        """Rates since the previous call, frame age as of now."""
        now = time.monotonic()
        then, frames, updates = self._since
        self._since = now, self.frames, self.updates
        newest, arrival, span = self.newest, self.drawn.arrival_s, now - then
        rows = newest.rows if newest else np.zeros((0, 7))
        return Status(
            level=self.level,
            line=newest.line if newest else None,
            fps=round((self.frames - frames) / span, 1),
            detector_hz=round((self.updates - updates) / span, 1),
            infer_ms=round(newest.ms["inference"]) if newest else None,
            frame_age_ms=None if arrival is None else round(1000 * (now - arrival)),
            temp_c=soc_temp(),
            counts=dict(Counter(YOLO_NAMES[int(c)] for c in rows[:, 5])),
            total=len(rows),
        )


def run(
    frames: Iterator[Frame],
    tracking: Tracking,
    fps: float,
    encoder: Encoder,
    showing: Showing,
    record: TextIO | None = None,
    degradation: Degradation | None = None,
) -> None:
    """Each frame: feed tracking, draw the newest tracks into it, encode it, record it."""
    n = updates = drops = 0
    start = prev = gap = 0.0
    seen: dict[int, tuple[str, float]] = {}  # recent frames' names and arrivals, by index
    drawn = Drawn()
    for frame in frames:
        now = frame.arrival
        if not n:
            start = prev = now
        seen[frame.index] = (frame.name, now)
        seen.pop(frame.index - SEEN, None)
        if not frame.lost:
            tracking.put(frame.i420, frame.index, frame.stamp)
        got = tracking.poll()
        newest = tracking.newest
        if newest is None:
            drawn = Drawn()
        elif got:
            name, arrival = seen.get(newest.index, (None, None))
            drawn = Drawn(name, arrival, newest.rows.tolist(), newest.line)
        if degradation:
            if frame.lost or newest is None:
                degradation.reset()
            else:
                degradation.step(now, got)
            tracking.use(degradation.line)
        if frame.lost:
            level = Level.CAMERA_LOST
        elif newest is None:
            level = Level.TRACKING_DOWN
        else:
            reduced = degradation and degradation.reduced
            level = Level.REDUCED_DETECTOR if reduced else Level.NORMAL
        if level != showing.level:
            logger.info(f"degradation level {level.label} at {now:.3f} s, {soc_temp()} °C")
        showing.newest, showing.drawn, showing.level = newest, drawn, level
        showing.updates += len(got)
        shown_drawn = Drawn() if frame.lost else drawn
        boxed = overlay(frame.i420, newest.rows) if newest and not frame.lost else frame.i420
        if encoder.write(boxed):
            showing.frames += 1
            if record:
                shown = ShownFrame(
                    frame=frame.name,
                    arrival_s=now,
                    drawn=shown_drawn.name,
                    drawn_arrival_s=shown_drawn.arrival_s,
                    tracks=shown_drawn.tracks,
                    line=shown_drawn.line,
                    level=level,
                )
                record.write(shown_line(shown))
        updates += len(got)
        step = now - prev
        if step > 1.5 / fps:
            drops += round(step * fps) - 1
        n, gap, prev = n + 1, max(gap, step), now
        if now - start >= LOG_S:
            ms = " ".join(f"{k} {v:.1f}" for k, v in newest.ms.items()) if newest else "-"
            logger.info(
                f"{(n - 1) / (now - start):.2f} frames/s, {drops} dropped "
                f"(max gap {1000 * gap:.0f} ms), {updates / (now - start):.2f} tracks/s "
                f"(ms: {ms}), {soc_temp()} °C{'' if newest else ', tracking down'}"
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
    degrades = edge.degradation.on
    threads = len(edge.tracking_cores)
    lines: Lines = ()
    for each in [line, edge.fallback_line] if degrades else [line]:
        model = model_dir(edge, each)
        if not model.is_dir():
            pull = "python3 -m mlops_cv.edge.track_view --pull-only"
            raise StartupError(f"no model at {model} — run `{pull}`")
        lines += ((str(each), functools.partial(NcnnDetector, model, each.imgsz, threads)),)
    if missing := set(edge.video_cores + edge.tracking_cores) - os.sched_getaffinity(0):
        raise StartupError(f"cores {sorted(missing)} unavailable — set EDGE__*_CORES")
    pin(edge.video_cores)  # rpicam-vid inherits it
    cv2.setNumThreads(len(edge.video_cores))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # systemd's stop runs the clean-up
    if not shutil.which("ffmpeg"):
        raise StartupError("ffmpeg not found — flash the edge image (yocto/README.md)")
    if args.replay:
        replay_file = replay_record(edge.replay_dir, args.replay, edge.frame_size)
        frames, fps = replay(edge.replay_dir, replay_file), replay_file.fps
    else:
        lost = lost_frame(edge.frame_size) if degrades else None
        frames = camera(
            camera_command(edge), edge.frame_size, lost, edge.camera_fps, edge.degradation
        )
        fps = edge.camera_fps
    with contextlib.ExitStack() as stack:
        showing = Showing()
        try:
            page = Page(edge.page_port, showing.status)
        except OSError as exc:
            raise StartupError(
                f"operator page port {edge.page_port}: {exc} — `systemctl stop mlops-cv-edge` "
                "if it runs, else set EDGE__PAGE_PORT"
            ) from None
        stack.callback(page.close)
        record = None
        if path := edge.shown_record:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                record = stack.enter_context(path.open("x"))
            except FileExistsError:
                raise StartupError(
                    f"{path} exists — move it away or name a new file in EDGE__SHOWN_RECORD"
                ) from None
        tracking = Tracking(
            multiprocessing.get_context("spawn"),
            i420_shape(edge.frame_size),
            lines,
            edge.tracker,
            edge.tracking_cores,
        )
        stack.callback(tracking.stop)
        command = encoder_command(edge.frame_size, fps, edge.video_socket)
        encoder = Encoder(command, edge.video_socket)
        stack.callback(encoder.close)
        stack.enter_context(contextlib.closing(frames))
        logger.info(f"tracking {line} on {args.replay or 'the camera'}, page on :{page.port}")
        degradation = (
            Degradation(edge.degradation, str(line), str(edge.fallback_line)) if degrades else None
        )
        try:
            run(frames, tracking, fps, encoder, showing, record, degradation)
        except EOFError as exc:
            logger.error(f"{exc} — exiting; systemd restarts the service")
            return 1
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
