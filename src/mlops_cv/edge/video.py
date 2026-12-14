"""The video path's output: the overlay, libx264 into MediaMTX, and the operator page."""

from __future__ import annotations

import contextlib
import logging
import subprocess
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, computed_field

from mlops_cv.data.convert_visdrone_vid import YOLO_NAMES
from mlops_cv.tracking.edge_record import Level

logger = logging.getLogger(__name__)

COLORS = ((0, 220, 0), (0, 165, 255), (255, 0, 255))
FONT = cv2.FONT_HERSHEY_SIMPLEX
PAGE = Path(__file__).with_name("track_view.html")
RETRY_S = 1.0  # between encoder starts: one that can't connect exits at once
STATUS_S = 1.0  # the status line's period; the browser calls the link lost after 2 s without one


def overlay(i420: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``i420`` with each x1 y1 x2 y2 conf cls track_id row boxed and labelled with class and id."""
    if not len(rows):
        return i420
    bgr = cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420)
    for x1, y1, x2, y2, _, cls, track_id in rows.astype(int):
        color = COLORS[cls % len(COLORS)]
        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
        label = f"{YOLO_NAMES[cls]} {track_id}"
        (w, h), base = cv2.getTextSize(label, FONT, 0.6, 2)
        top = max(y1 - h - base - 4, 0)  # a box at the frame's top gets its label inside
        cv2.rectangle(bgr, (x1, top), (x1 + w + 4, top + h + base + 4), color, -1)
        cv2.putText(bgr, label, (x1 + 2, top + h + 2), FONT, 0.6, (0, 0, 0), 2)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)


def lost_frame(size: tuple[int, int]) -> np.ndarray:
    """The I420 frame the stream shows while the camera is lost."""
    bgr = np.full((size[1], size[0], 3), 40, np.uint8)
    text, font, scale, thick = "CAMERA LOST", cv2.FONT_HERSHEY_SIMPLEX, size[1] / 360, 3
    (w, h), _ = cv2.getTextSize(text, font, scale, thick)
    org = ((size[0] - w) // 2, (size[1] + h) // 2)
    cv2.putText(bgr, text, org, font, scale, (255, 255, 255), thick)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)


def encoder_command(size: tuple[int, int], fps: float, socket: Path) -> list[str]:
    """Raw I420 on stdin -> H.264 constrained baseline in MPEG-TS, into MediaMTX's socket."""
    return [
        *("ffmpeg", "-hide_banner", "-nostats", "-loglevel", "warning"),
        *("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{size[0]}x{size[1]}"),
        *("-framerate", f"{fps:g}", "-i", "pipe:0"),
        *("-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency"),
        *("-profile:v", "baseline", "-pix_fmt", "yuv420p", "-g", str(round(fps))),
        *("-b:v", "2M", "-maxrate", "2M", "-bufsize", "400k", "-threads", "1"),
        *("-f", "mpegts", f"unix:{socket}"),
    ]


class Encoder:
    """The ffmpeg child, started once MediaMTX's socket exists and again whenever it exits."""

    def __init__(self, command: list[str], socket: Path) -> None:
        self.command, self.socket = command, socket
        self.proc: subprocess.Popen[bytes] | None = None
        self.retry_at = 0.0

    def write(self, i420: np.ndarray) -> bool:
        """One frame into the encoder, blocking while it is behind; False: dropped, it is down."""
        if self.proc is None:
            # MediaMTX drops the socket for ~5 s of every 15 s while nothing writes to it.
            if time.monotonic() < self.retry_at or not self.socket.exists():
                return False
            self.retry_at = time.monotonic() + RETRY_S
            try:
                self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE)
            except OSError as exc:
                logger.error(f"{self.command[0]} didn't start ({exc}), retrying")
                return False
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(i420.data)
            self.proc.stdin.flush()
        except BrokenPipeError:
            logger.warning(f"{self.command[0]} exited ({self.proc.wait()}), restarting")
            self.close()
            return False
        return True

    def close(self) -> None:
        if self.proc is None:
            return
        with contextlib.suppress(BrokenPipeError):
            self.proc.stdin.close()  # pyright: ignore[reportOptionalMemberAccess]
        self.proc.wait()
        self.proc = None


class Status(BaseModel):
    """The operator page's status line; the browser adds the link state."""

    level: Level
    line: str | None
    fps: float  # frames into the encoder
    detector_hz: float
    infer_ms: int | None
    frame_age_ms: int | None  # of the frame whose tracks are drawn
    temp_c: float | None
    counts: dict[str, int]
    total: int

    @computed_field
    @property
    def level_name(self) -> str:
        return self.level.label


class Page:
    """The operator page and its SSE status line, served from daemon threads."""

    def __init__(self, port: int, status: Callable[[], Status]) -> None:
        self.status, self.version = b"", 0
        self.changed = threading.Condition()
        self.closed = threading.Event()
        html, page = PAGE.read_bytes(), self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                elif self.path == "/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    page.stream(self.wfile)
                else:
                    self.send_error(404)

        self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        threading.Thread(target=self._beat, args=(status,), daemon=True).start()

    def _beat(self, status: Callable[[], Status]) -> None:
        """A status every period, frames or not: a stalled video still shows a live link."""
        while not self.closed.wait(STATUS_S):
            try:
                body = status().model_dump_json().encode()
            except Exception:
                logger.exception("status line failed")
                continue
            with self.changed:
                self.status, self.version = body, self.version + 1
                self.changed.notify_all()

    def stream(self, out: Any) -> None:
        """Each status from the newest on, until the client goes away."""
        sent = 0
        try:
            while True:
                with self.changed:
                    while self.version == sent:
                        self.changed.wait()
                    sent, status = self.version, self.status
                out.write(b"data: " + status + b"\n\n")
                out.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def close(self) -> None:
        self.closed.set()
        self.server.shutdown()
        self.server.server_close()
