"""The video path: the overlay, the encoder child into MediaMTX's socket, the operator page."""

from __future__ import annotations

import itertools
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from mlops_cv.edge import video
from mlops_cv.tracking.edge_record import Level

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
    strip = bgr[10:28, 22:60].reshape(-1, 3).astype(int)  # the label above the box
    in_colour = (np.abs(strip - video.COLORS[1]).max(axis=1) < 40).mean()
    in_black = (strip.max(axis=1) < 50).mean()
    assert in_colour > 0.4 and in_black > 0.1  # black text on a filled strip


def test_a_box_at_the_top_edge_keeps_its_label_in_the_frame() -> None:
    rows = np.array([[20, 0, 100, 60, 0.9, 1, 7]], np.float32)
    bgr = cv2.cvtColor(video.overlay(grey_i420(), rows), cv2.COLOR_YUV2BGR_I420)
    assert (bgr[2:18, 22:60].max(axis=2) < 50).any()  # black text inside the box's top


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
    assert encoder.write(np.full(3, 1, np.uint8)) is False
    assert encoder.proc is None and not out.exists()
    socket.touch()
    assert encoder.write(np.full(3, 2, np.uint8)) is True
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


STATUS = video.Status(
    level=0,
    line="yolo26n@640",
    fps=30.0,
    detector_hz=11.3,
    infer_ms=68,
    frame_age_ms=120,
    temp_c=61.5,
    counts={"vehicle": 2},
    total=2,
)


@pytest.fixture
def page(monkeypatch):
    monkeypatch.setattr(video, "STATUS_S", 0.05)
    statuses = iter(STATUS.model_copy(update={"fps": float(i)}) for i in itertools.count())
    page = video.Page(0, lambda: next(statuses))
    yield page
    page.close()


def test_the_page_is_the_whep_player_and_status_line(page) -> None:
    with urllib.request.urlopen(f"http://127.0.0.1:{page.port}/", timeout=5) as r:
        html = r.read().decode()
    assert "MediaMTXWebRTCReader" in html
    assert "EventSource('/events')" in html and "getStats" in html


def test_every_status_field_has_its_place_on_the_page() -> None:
    html = video.PAGE.read_text()
    assert [f for f in video.Status.model_fields if f'id="{f}"' not in html] == []


def test_the_page_streams_a_status_every_period_without_frames(page) -> None:
    """The heartbeat: a stalled frame loop must not read as a lost link."""
    with urllib.request.urlopen(f"http://127.0.0.1:{page.port}/events", timeout=5) as r:
        assert r.headers["Content-Type"] == "text/event-stream"
        first = video.Status.model_validate_json(r.readline().removeprefix(b"data: "))
        assert r.readline() == b"\n"
        second = video.Status.model_validate_json(r.readline().removeprefix(b"data: "))
    assert first.model_copy(update={"fps": 30.0}) == STATUS
    assert second.fps > first.fps


def test_a_failing_status_skips_a_beat_not_the_heartbeat(monkeypatch) -> None:
    monkeypatch.setattr(video, "STATUS_S", 0.05)
    calls = itertools.count()
    page = video.Page(0, lambda: STATUS if next(calls) else 1 / 0)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{page.port}/events", timeout=5) as r:
            assert video.Status.model_validate_json(r.readline().removeprefix(b"data: ")) == STATUS
    finally:
        page.close()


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


def test_an_encoder_that_cannot_start_is_logged_and_retried(tmp_path, caplog) -> None:
    """A missing binary mid-run is no startup error: main checks it before the first frame."""
    socket = tmp_path / "view.sock"
    socket.touch()
    encoder = video.Encoder([str(tmp_path / "no-ffmpeg")], socket)
    with caplog.at_level("ERROR"):
        assert encoder.write(np.zeros(3, np.uint8)) is False
    assert "no-ffmpeg" in caplog.text and encoder.proc is None


def test_the_lost_frame_is_a_whole_i420_frame_with_text() -> None:
    frame = video.lost_frame((128, 64))
    assert frame.shape == (96, 128) and frame.dtype == np.uint8
    luma = frame[:64]
    assert luma.min() < 60 and luma.max() > 200  # white text on dark grey


def test_the_status_names_its_level_for_the_page() -> None:
    """The page shows the name the status sends: the levels are listed only in the enum."""
    sent = json.loads(STATUS.model_copy(update={"level": Level.TRACKING_DOWN}).model_dump_json())
    assert (sent["level"], sent["level_name"]) == (2, "L2 tracking down")
    assert "s.level_name" in video.PAGE.read_text()
