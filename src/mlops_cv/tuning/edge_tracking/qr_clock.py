"""Glass-to-glass by QR clock: screenshot the clock page, then decode both QRs per screenshot.

The page shows the desktop's time as a QR beside the Pi's video, and the Pi's camera films the page.
In one screenshot, the clock QR is "now" and the newest QR inside the video is when the camera saw
it: their difference is glass-to-glass, with no clock sync and the screenshot's own delay cancelled.

    uv run --with playwright==1.66.0 python -m mlops_cv.tuning.edge_tracking.qr_clock capture \
        --whep http://raspberrypi5.local:8889/view/whep --out <dir>
    uv run python -m mlops_cv.tuning.edge_tracking.qr_clock analyse <dir>
"""

# pyright: reportMissingImports=false
# playwright is off the lock: docs/tuning/edge-tracking.md runs it with `uv run --with`

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from urllib.parse import urlencode

import cv2
import numpy as np

logger = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("qr_clock.html")
REGIONS = ("clock", "video")  # the page's element ids, cropped out of each screenshot


def capture(source: dict[str, str], out: Path, seconds: float, rate: float, headless: bool) -> None:
    """Open the page in full-screen Chrome, for the camera; save ``rate`` screenshots a second."""
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome",
            headless=headless,
            args=["--autoplay-policy=no-user-gesture-required"],
        )
        page = browser.new_page(no_viewport=True)
        cdp = page.context.new_cdp_session(page)  # --start-fullscreen is ignored on Wayland
        window = cdp.send("Browser.getWindowForTarget")["windowId"]
        cdp.send(
            "Browser.setWindowBounds", {"windowId": window, "bounds": {"windowState": "fullscreen"}}
        )
        page.goto(f"{PAGE.as_uri()}?{urlencode(source)}")
        page.wait_for_function("document.getElementById('video').currentTime > 0", timeout=30_000)
        layout = {}
        for region in REGIONS:
            box = page.locator(f"#{region}").bounding_box()
            assert box is not None, f"#{region} is not on the page"
            layout[region] = [round(box[k]) for k in ("x", "y", "width", "height")]
        (out / "layout.json").write_text(json.dumps(layout))
        due = time.monotonic()
        for i in range(round(seconds * rate)):
            page.screenshot(path=out / f"{i:05d}.jpg", type="jpeg", quality=90, scale="css")
            due += 1 / rate
            time.sleep(max(0.0, due - time.monotonic()))
        browser.close()


def _newest(image: np.ndarray) -> int | None:
    """The latest time among the QRs in ``image``: the video also shows older copies of itself."""
    # the ArUco-based detector: the classic one misses one of two QRs in a frame
    ok, texts, _, _ = cv2.QRCodeDetectorAruco().detectAndDecodeMulti(image)
    return max((int(t) for t in texts if t.isdigit()), default=None) if ok else None


def analyse(shots: Path) -> dict[str, object]:
    """Per screenshot, clock QR minus the video's newest QR (ms); unreadable ones only counted."""
    layout = json.loads((shots / "layout.json").read_text())
    paths = sorted(shots.glob("*.jpg"))
    read: dict[str, list[int | None]] = {region: [] for region in REGIONS}
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"cannot decode {path}")
        for region in REGIONS:
            x, y, w, h = layout[region]
            read[region].append(_newest(image[y : y + h, x : x + w]))
    ms = [c - v for c, v in zip(*read.values(), strict=True) if c is not None and v is not None]
    stats = (
        dict(zip(("p50", "p95", "max"), np.percentile(ms, [50, 95, 100]).tolist(), strict=True))
        if ms
        else {}
    )
    return {
        "screenshots": len(paths),
        **{f"{region}_read": sum(v is not None for v in read[region]) for region in REGIONS},
        "read_rate": len(ms) / len(paths) if paths else 0.0,
        "glass_to_glass_ms": ms,
        **stats,
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description="Glass-to-glass by QR clock: capture, then analyse.")
    sub = p.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture", help="screenshot the clock page beside a stream")
    source = cap.add_mutually_exclusive_group(required=True)
    source.add_argument("--whep", help="WHEP URL of the stream to play")
    source.add_argument("--video", help="URL of a video file to loop instead")
    cap.add_argument("--out", type=Path, required=True, help="directory for screenshots")
    cap.add_argument("--seconds", type=float, default=120)
    cap.add_argument("--rate", type=float, default=10, help="screenshots per second")
    cap.add_argument("--headless", action="store_true", help="no window (no camera can film it)")
    ana = sub.add_parser("analyse", help="decode a capture's screenshots")
    ana.add_argument("shots", type=Path)
    args = p.parse_args(argv)

    if args.command == "capture":
        src = {"whep": args.whep} if args.whep else {"video": args.video}
        capture(src, args.out, args.seconds, args.rate, args.headless)
        logger.info(f"{len(list(args.out.glob('*.jpg')))} screenshots in {args.out}")
        return 0
    result = analyse(args.shots)
    (args.shots / "glass_to_glass.json").write_text(json.dumps(result, indent=1))
    summary = {k: v for k, v in result.items() if k != "glass_to_glass_ms"}
    logger.info(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
