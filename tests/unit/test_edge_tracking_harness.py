"""Edge-tracking harness: the QR clock analysis and the CPU hog's pinning."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from mlops_cv.tuning.edge_tracking import qr_clock

LAYOUT = {"clock": [0, 0, 400, 400], "video": [400, 0, 880, 720]}


def qr(text: str, size: int) -> np.ndarray:
    """A black-on-white QR of ``text``, ``size`` px square with its quiet zone."""
    code = cv2.QRCodeEncoder.create().encode(text)
    code = cv2.copyMakeBorder(code, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    return cv2.resize(code, (size, size), interpolation=cv2.INTER_NEAREST)


def screenshot(clock: str, video: list[tuple[str, int, int, int]]) -> np.ndarray:
    """A 1280x720 page: the clock QR top left, and QRs placed at (x, y, size) in the video."""
    page = np.full((720, 1280), 255, np.uint8)
    page[:360, :360] = qr(clock, 360)
    for text, x, y, size in video:
        page[y : y + size, x : x + size] = qr(text, size)
    return cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)


def test_glass_to_glass_is_clock_minus_the_newest_qr_in_the_video(tmp_path: Path) -> None:
    (tmp_path / "layout.json").write_text(json.dumps(LAYOUT))
    shots = [
        screenshot("1797176717150", [("1797176717000", 500, 100, 300)]),
        # the camera also films the video itself: an older, smaller QR inside it
        screenshot(
            "1797176718000",
            [("1797176717770", 500, 100, 300), ("1797176717500", 900, 400, 200)],
        ),
        screenshot("1797176719000", []),  # nothing readable in the video
    ]
    for i, shot in enumerate(shots):
        cv2.imwrite(str(tmp_path / f"{i:05d}.jpg"), shot)

    result = qr_clock.analyse(tmp_path)

    assert result["glass_to_glass_ms"] == [150, 230]
    assert (result["screenshots"], result["clock_read"], result["video_read"]) == (3, 3, 2)
    assert result["read_rate"] == pytest.approx(2 / 3)


@pytest.mark.skipif((os.cpu_count() or 0) < 4, reason="needs cores 1-3")
def test_hog_spins_on_cores_1_to_3_only() -> None:
    hog = subprocess.Popen(
        [sys.executable, "-m", "mlops_cv.tuning.edge_tracking.hog", "--spinners", "1"]
    )
    children = Path(f"/proc/{hog.pid}/task/{hog.pid}/children")
    try:
        deadline = time.monotonic() + 20
        while not (spinners := children.read_text().split()) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert spinners, "no spinner started"
        assert os.sched_getaffinity(hog.pid) == {1, 2, 3}
        assert all(os.sched_getaffinity(int(pid)) == {1, 2, 3} for pid in spinners)
    finally:
        hog.terminate()
        hog.wait(10)
    time.sleep(0.5)
    assert not any(Path(f"/proc/{pid}").exists() for pid in spinners)  # stopping the hog stops all
