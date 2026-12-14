"""Glass-to-glass by QR clock: screenshot the clock page beside the video, decode both QRs."""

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

from mlops_cv.startup import StartupError, exits_on_startup_error

logger = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("qr_clock.html")
REGIONS = ("clock", "video")  # the page's element ids, cropped out of each screenshot
PLAYWRIGHT = "playwright==1.66.0"
# Beyond this the video froze or a QR misread: 8x the 250 ms bar, and never latency to report.
MAX_MS = 2000
MIN_READ_RATE = 0.8  # below it the capture is repeated
# The filmed QR holds each time this long; why: docs/tuning/edge-tracking.md "QR clock".
HOLD_MS = 50


def capture(
    source: dict[str, str], out: Path, seconds: float, rate: float, headless: bool, hold_ms: int
) -> None:
    """Open the page in full-screen Chrome, for the camera; save ``rate`` screenshots a second."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise StartupError(f"no playwright: run this with `uv run --with {PLAYWRIGHT}`") from exc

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
        page.goto(f"{PAGE.as_uri()}?{urlencode({**source, 'hold': hold_ms})}")
        page.wait_for_function("document.getElementById('video').currentTime > 0", timeout=30_000)
        layout: dict[str, object] = {"hold_ms": hold_ms}
        for region in REGIONS:
            box = page.locator(f"#{region}").bounding_box()
            if box is None:
                raise RuntimeError(f"#{region} is not laid out on {PAGE}")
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
    """Per screenshot, clock QR minus the video's newest QR, less half the hold (ms)."""
    layout_file = shots / "layout.json"
    if not layout_file.is_file():
        raise StartupError(f"no {layout_file}: run `qr_clock capture --out {shots}` first")
    layout = json.loads(layout_file.read_text())
    paths = sorted(shots.glob("*.jpg"))
    read: dict[str, list[int | None]] = {region: [] for region in REGIONS}
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"cannot decode {path}")
        for region in REGIONS:
            x, y, w, h = layout[region]
            read[region].append(_newest(image[y : y + h, x : x + w]))
    # the camera saw the held QR some time within its hold: its middle, on average
    half = layout.get("hold_ms", 0) / 2
    both = [
        c - v - half for c, v in zip(*read.values(), strict=True) if c is not None and v is not None
    ]
    ms = [d for d in both if 0 <= d <= MAX_MS]
    rate = len(ms) / len(paths) if paths else 0.0
    stats = (
        dict(zip(("p50", "p95", "max"), np.percentile(ms, [50, 95, 100]).tolist(), strict=True))
        if ms
        else {}
    )
    return {
        "screenshots": len(paths),
        **{f"{region}_read": sum(v is not None for v in read[region]) for region in REGIONS},
        "out_of_window": len(both) - len(ms),
        "read_rate": rate,
        "repeat": rate < MIN_READ_RATE,
        "glass_to_glass_ms": ms,
        **stats,
    }


@exits_on_startup_error
def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture", help="screenshot the clock page beside a stream")
    source = cap.add_mutually_exclusive_group(required=True)
    source.add_argument("--whep", help="WHEP URL of the stream to play")
    source.add_argument("--video", help="URL of a video file to loop instead")
    cap.add_argument("--out", type=Path, required=True, help="directory for screenshots")
    cap.add_argument("--seconds", type=float, default=120)
    cap.add_argument("--rate", type=float, default=10, help="screenshots per second")
    cap.add_argument("--headless", action="store_true", help="no window (no camera can film it)")
    cap.add_argument("--hold", type=int, default=HOLD_MS, help="ms the filmed QR holds each time")
    ana = sub.add_parser("analyse", help="decode a capture's screenshots")
    ana.add_argument("shots", type=Path)
    args = p.parse_args(argv)

    if args.command == "capture":
        src = {"whep": args.whep} if args.whep else {"video": args.video}
        capture(src, args.out, args.seconds, args.rate, args.headless, args.hold)
        logger.info(f"{len(list(args.out.glob('*.jpg')))} screenshots in {args.out}")
        return 0
    result = analyse(args.shots)
    (args.shots / "glass_to_glass.json").write_text(json.dumps(result, indent=1))
    logger.info(json.dumps({k: v for k, v in result.items() if k != "glass_to_glass_ms"}))
    if result["repeat"]:
        logger.error(f"under {MIN_READ_RATE:.0%} of screenshots readable: repeat the capture")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
