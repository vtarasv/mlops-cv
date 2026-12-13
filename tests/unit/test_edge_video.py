"""The video path: the overlay, the encoder child into MediaMTX's socket, the operator page."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from mlops_cv.edge import video

W, H = 128, 64
GREY = 128


def grey_i420() -> np.ndarray:
    bgr = np.full((H, W, 3), GREY, np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)


def test_the_overlay_boxes_each_track_in_its_class_colour_and_labels_it() -> None:
    frame = grey_i420()
    rows = np.array([[20, 30, 100, 60, 0.9, 1, 7]], np.float32)
    out = video.overlay(frame, rows)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert (frame == grey_i420()).all()  # the source frame is left untouched
    bgr = cv2.cvtColor(out, cv2.COLOR_YUV2BGR_I420)
    # The left edge, 2 px wide, in the vehicle colour (chroma is shared by 2x2 pixels).
    edge = bgr[40:50, 20:22].reshape(-1, 3).astype(int).mean(axis=0)
    assert np.abs(edge - video.COLORS[1]).max() < 40
    assert np.abs(bgr[44:50, 50:70].astype(int) - GREY).max() <= 2  # inside: untouched
    assert np.abs(bgr[18:26, 20:60].astype(int) - GREY).max() > 60  # the label above the box


def test_no_tracks_leave_the_frame_as_it_came() -> None:
    frame = grey_i420()
    assert video.overlay(frame, np.zeros((0, 7))) is frame


def test_the_encoder_command_is_the_measured_one() -> None:
    """libx264 constrained baseline, zero latency, one thread, 1 s IDR interval, 2 Mbit/s."""
    cmd = " ".join(video.encoder_command((1280, 720), 30.0, Path("/run/mediamtx/view.sock")))
    assert cmd.startswith("ffmpeg ")
    for flag in (
        "-f rawvideo -pix_fmt yuv420p -s 1280x720 -framerate 30 -i pipe:0",
        "-c:v libx264 -preset ultrafast -tune zerolatency -profile:v baseline -pix_fmt yuv420p",
        "-g 30 ",
        "-b:v 2M -maxrate 2M -bufsize 400k -threads 1",
    ):
        assert flag in cmd
    assert cmd.endswith("-f mpegts unix:/run/mediamtx/view.sock")


def sink(out: Path, frames: int | None = None) -> list[str]:
    """A stand-in ffmpeg appending its input to ``out``; it exits after ``frames`` if given."""
    n = "None" if frames is None else str(frames * 3)
    code = (
        "import sys\n"
        f"n = {n}\n"
        f"with open({str(out)!r}, 'ab') as f:\n"
        "    while n is None or n > 0:\n"
        "        b = sys.stdin.buffer.read(3)\n"
        "        if not b: break\n"
        "        f.write(b); f.flush(); n = None if n is None else n - 3\n"
    )
    return [sys.executable, "-c", code]


def test_the_encoder_waits_for_the_socket_and_drops_frames_meanwhile(tmp_path) -> None:
    socket, out = tmp_path / "view.sock", tmp_path / "out"
    encoder = video.Encoder(sink(out), socket)
    encoder.write(np.full(3, 1, np.uint8))
    assert encoder.proc is None and not out.exists()
    socket.touch()
    encoder.write(np.full(3, 2, np.uint8))
    encoder.close()
    assert out.read_bytes() == bytes([2, 2, 2])


def test_a_dead_encoder_is_restarted_on_a_later_frame(tmp_path, monkeypatch) -> None:
    """ffmpeg exits when MediaMTX goes away (or the socket vanished before it connected)."""
    socket, out = tmp_path / "view.sock", tmp_path / "out"
    clock = [100.0]
    monkeypatch.setattr(video.time, "monotonic", lambda: clock[0])
    socket.touch()
    encoder = video.Encoder(sink(out, frames=1), socket)
    big = np.full(1 << 20, 3, np.uint8)  # beyond a pipe's buffer: the write meets the exit
    encoder.write(np.full(3, 1, np.uint8))
    for _ in range(100):
        if encoder.proc is None:
            break
        encoder.write(big)
    assert encoder.proc is None
    clock[0] += video.RETRY_S
    encoder.command = sink(out)
    encoder.write(np.full(3, 4, np.uint8))
    encoder.close()
    assert out.read_bytes() == bytes([1, 1, 1, 4, 4, 4])


@pytest.fixture
def page():
    page = video.Page(0)
    yield page
    page.close()


def test_the_page_is_the_whep_player_and_status_line(page) -> None:
    with urllib.request.urlopen(f"http://127.0.0.1:{page.port}/", timeout=5) as r:
        html = r.read().decode()
    assert "MediaMTXWebRTCReader" in html
    assert "EventSource('/events')" in html and "getStats" in html


def test_the_page_streams_each_published_status_as_an_event(page) -> None:
    page.publish({"fps": 30.0, "level": 0})
    with urllib.request.urlopen(f"http://127.0.0.1:{page.port}/events", timeout=5) as r:
        assert r.headers["Content-Type"] == "text/event-stream"
        assert json.loads(r.readline().removeprefix(b"data: ")) == {"fps": 30.0, "level": 0}
        assert r.readline() == b"\n"
        page.publish({"fps": 29.0, "level": 2})
        assert json.loads(r.readline().removeprefix(b"data: ")) == {"fps": 29.0, "level": 2}


def test_a_failing_encoder_is_retried_at_most_once_a_second(tmp_path, monkeypatch) -> None:
    """An ffmpeg that can't connect exits at once: restarting it every frame would load core 0."""
    socket, starts = tmp_path / "view.sock", tmp_path / "starts"
    socket.touch()
    code = f"open({str(starts)!r}, 'a').write('x')"
    encoder = video.Encoder([sys.executable, "-c", code], socket)
    clock = [100.0]
    monkeypatch.setattr(video.time, "monotonic", lambda: clock[0])
    big = np.zeros(1 << 20, np.uint8)
    for _ in range(5):
        encoder.write(big)
    assert starts.read_text() == "x"
    clock[0] += video.RETRY_S
    encoder.write(big)
    assert starts.read_text() == "xx"
