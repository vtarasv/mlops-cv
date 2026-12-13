"""On-device half of the edge gate: latency and a detections dump per published NCNN variant.

Torch-free: the variants run on `edge.runtime`, and the desktop scores the dumps
(`python -m mlops_cv.optimize.edge_gate`). The tracking mode adds a tracks dump over every frame
of the test sequences, with stage timings and thermals.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from mlops_cv import benchmark as benchmark_mod
from mlops_cv.config import Settings, get_settings
from mlops_cv.config.settings import EdgeTrackerSettings
from mlops_cv.data.subset import IMAGES_DIRNAME, frame_name
from mlops_cv.data.visdrone_vid import FPS, sequences_dir
from mlops_cv.edge.runtime import NcnnDetector
from mlops_cv.edge.tracker import Detector, Tracker, track
from mlops_cv.optimize.variants import EDGE, Variant, served_variant
from mlops_cv.serving.prepost import load_image
from mlops_cv.startup import StartupError, exits_on_startup_error
from mlops_cv.tracking import champion, client, edge_record
from mlops_cv.tracking.metric_keys import (
    FRAME_TO_TRACKS_RATE,
    TRACKING_STAGES,
    metric_key,
    stage_latency_key,
    variant_device_latency_prefix,
    variant_device_tracking_prefix,
)
from mlops_cv.tracking.resolve import download, ncnn_artifacts, record_run_id

logger = logging.getLogger(__name__)

# The split the device dumps: the one the desktop's readings come from.
SPLIT = "test"

# ultralytics val's NMS settings. A single-label dump reads 0.30 pt lower.
VAL_SETTINGS = {"conf": 0.001, "iou": 0.7, "max_det": 300, "multi_label": True}

# Packages whose versions move the device's detections, tagged so a failed gate can be explained.
VERSIONED_PACKAGES = ("ncnn", "numpy", "opencv-python", "opencv-python-headless")

# Decoded frames held at once: the largest test sequence decodes to 3.3 GB.
CHUNK_BYTES = 1.2e9
DECODE_THREADS = 4
STAGE_PERCENTILES = (50, 95, 99)
TEMP = Path("/sys/class/thermal/thermal_zone0/temp")  # SoC, millidegrees C
ARM_CLOCK = Path("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq")  # kHz, every core


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    """CLI parser. Constructed with no heavy imports so it stays testable in CI."""
    p = argparse.ArgumentParser(
        description="Time a model version's published NCNN variants on this device and dump "
        "their test-split detections onto the version's record run, for the desktop to score."
    )
    p.add_argument(
        "--model-version",
        default=None,
        help=f"registered {settings.mlflow.registered_model(EDGE)} version "
        "(default: the champion alias)",
    )
    p.add_argument(
        "--variants",
        default=None,
        help="comma-separated NCNN variant names to measure (default: every published one)",
    )
    p.add_argument(
        "--device-label",
        default="pi5",
        help="namespace for this device's readings: optimize/<variant>/device/<label>",
    )
    p.add_argument(
        "--tracking",
        action="store_true",
        help="also track every frame of the test sequences (DATA__RAW_DIR) and dump the tracks",
    )
    p.add_argument(
        "--threads", type=int, default=4, help="ncnn threads, set before the model loads"
    )
    return p


def installed_versions() -> dict[str, str]:
    """The installed ``VERSIONED_PACKAGES``; an OpenCV build installs one of its two wheels."""
    versions = {}
    for pkg in VERSIONED_PACKAGES:
        with contextlib.suppress(PackageNotFoundError):
            versions[pkg] = package_version(pkg)
    return versions


def pull_model(version: str | None, variant: str | None = None, dst: Path = Path("models")) -> Path:
    """Download one published NCNN variant of an edge ``version`` (``None``: the champion) into
    ``dst``; ``variant`` defaults to the served one at the version's training imgsz."""
    settings = get_settings()
    client.connect(settings, experiment=False)
    entity = champion.resolve(settings, version, target=EDGE)
    if variant is None:
        variant = served_variant(EDGE, champion.training_imgsz(entity.run_id)).name
    return download(ncnn_artifacts(entity.tags, [variant])[variant], dst)


def _read(path: Path) -> tuple[np.ndarray, float]:
    """A frame as cv2 decodes it (BGR), and the ms that took."""
    t = time.perf_counter()
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"cannot decode {path}")
    return np.asarray(frame), 1000 * (time.perf_counter() - t)


def tracking_pass(
    detector: Detector, sequences: list[Path], settings: EdgeTrackerSettings
) -> tuple[dict[str, np.ndarray], dict[str, list[float]]]:
    """Every frame of ``sequences``, decoded ahead in chunks: tracks per frame file name, and
    per-frame ms per stage. Timestamps are frame index / FPS, one fresh tracker per sequence."""
    tracks: dict[str, np.ndarray] = {}
    ms: dict[str, list[float]] = {stage: [] for stage in TRACKING_STAGES}
    with ThreadPoolExecutor(DECODE_THREADS) as pool:
        for seq in sequences:
            files = sorted(seq.glob("*.jpg"))
            per_chunk = max(1, int(CHUNK_BYTES // _read(files[0])[0].nbytes))
            tracker = Tracker(settings)
            for start in range(0, len(files), per_chunk):
                chunk = files[start : start + per_chunk]
                for i, (path, (frame, decode_ms)) in enumerate(
                    zip(chunk, list(pool.map(_read, chunk)), strict=True), start
                ):
                    rows, stage_ms = track(detector, tracker, frame, i / FPS)
                    tracks[f"{frame_name(seq.name, int(path.stem))}.jpg"] = rows
                    for stage, value in ({"decode": decode_ms} | stage_ms).items():
                        ms[stage].append(value)
            logger.info(f"{seq.name}: {len(files)} frames tracked")
    return tracks, ms


@contextlib.contextmanager
def thermal_log() -> Iterator[list[edge_record.ThermalSample]]:
    """SoC temperature and ARM clock at 1 Hz while the block runs."""
    samples: list[edge_record.ThermalSample] = []
    stop = threading.Event()
    t0 = time.monotonic()

    def sample() -> None:
        while True:
            samples.append(
                edge_record.ThermalSample(
                    t_s=time.monotonic() - t0,
                    temp_c=int(TEMP.read_text()) / 1000,
                    arm_mhz=int(ARM_CLOCK.read_text()) / 1000,
                )
            )
            if stop.wait(1.0):
                return

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield samples
    finally:
        stop.set()
        thread.join()


def tracking_metrics(ms: dict[str, list[float]], variant: str, label: str) -> dict[str, float]:
    """Stage percentiles, and the frame-to-tracks rate over every stage but decode."""
    out = {
        stage_latency_key(variant, label, stage, f"p{p}"): float(np.percentile(ms[stage], p))
        for stage in TRACKING_STAGES
        for p in STAGE_PERCENTILES
    }
    timed_s = sum(sum(ms[stage]) for stage in TRACKING_STAGES[1:]) / 1000
    rate_key = metric_key(variant_device_tracking_prefix(variant, label), FRAME_TO_TRACKS_RATE)
    return out | {rate_key: len(ms["decode"]) / timed_s}


def record_tracking_pass(
    mlflow: Any,
    detector: Detector,
    sequences: list[Path],
    settings: EdgeTrackerSettings,
    threads: int,
    variant: str,
    label: str,
) -> None:
    """Track every frame of ``sequences``; log the tracks, the timings and their readings."""
    with thermal_log() as thermal:
        tracks, ms = tracking_pass(detector, sequences, settings)
    timings = edge_record.TrackingTimings(threads=threads, stages_ms=ms, thermal=thermal)
    mlflow.log_dict(edge_record.to_payload(tracks), edge_record.tracks_path(label, variant))
    mlflow.log_dict(timings.model_dump(), edge_record.timings_path(label, variant))
    readings = tracking_metrics(ms, variant, label)
    mlflow.log_metrics(readings)
    rate = readings[
        metric_key(variant_device_tracking_prefix(variant, label), FRAME_TO_TRACKS_RATE)
    ]
    hottest = max((t.temp_c for t in thermal), default=float("nan"))
    logger.info(f"{variant}: {len(tracks)} frames at {rate:.2f} frames/s, SoC max {hottest} C")


@exits_on_startup_error
def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(message)s")
    args = build_parser(settings).parse_args(argv)
    label = args.device_label

    images_dir = settings.data.subset_dir / IMAGES_DIRNAME / SPLIT
    frames = sorted(images_dir.glob("*.jpg"))
    if not frames:
        raise StartupError(
            f"no {SPLIT} frames in {images_dir} (DATA__SUBSET_DIR) — rsync the split from the "
            "desktop, see 'Set up the Pi' in docs/edge.md"
        )
    seq_root = sequences_dir(settings.data.raw_dir, SPLIT)
    sequences = sorted(p for p in seq_root.glob("*") if p.is_dir())
    if args.tracking and not sequences:
        raise StartupError(
            f"no {SPLIT} sequences in {seq_root} (DATA__RAW_DIR) — rsync them from the desktop, "
            "see 'Set up the Pi' in docs/edge.md"
        )

    mlflow = client.connect(settings, experiment=False)
    version = champion.resolve(settings, args.model_version, target=EDGE)
    selected = ncnn_artifacts(version.tags, args.variants.split(",") if args.variants else None)
    if not selected:
        raise StartupError(
            f"version {version.version} advertises no NCNN artifacts — run the optimization "
            f"first (`make optimize`)"
        )
    record_run = record_run_id(selected.values())
    logger.info(
        f"measuring {settings.mlflow.registered_model(EDGE)} v{version.version} on '{label}' "
        f"-> run {record_run}: {', '.join(selected)}"
    )

    tags = mlflow.get_run(record_run).data.tags
    # New readings are ungated, and a package this device no longer has must not linger.
    stale = {edge_record.package_tag(label, p) for p in edge_record.package_versions(tags, label)}
    stale |= {edge_record.measured_tag(label)} & tags.keys()
    with mlflow.start_run(run_id=record_run):
        for tag in stale:
            mlflow.delete_tag(tag)
        mlflow.set_tags(
            {edge_record.package_tag(label, pkg): v for pkg, v in installed_versions().items()}
        )
        for variant_name, uri in selected.items():
            imgsz = Variant.parse(variant_name).imgsz
            detector = NcnnDetector(download(uri), imgsz, num_threads=args.threads)
            dump = {p.name: detector.predict(load_image(p), **VAL_SETTINGS) for p in frames}
            mlflow.log_dict(
                edge_record.to_payload(dump), edge_record.detections_path(label, variant_name)
            )
            prefix = variant_device_latency_prefix(variant_name, label)
            timings = benchmark_mod.time_calls(
                lambda path, detector=detector: detector.predict(load_image(path)),
                benchmark_mod.latency_frames(images_dir),
            )
            latency = benchmark_mod.latency_metrics(timings, prefix=prefix)
            mlflow.log_metrics(latency)
            logger.info(
                f"{variant_name}: {sum(map(len, dump.values()))} detections over {len(dump)} "
                f"frames, p50={latency[metric_key(prefix, 'p50_ms')]:.1f}ms"
            )
            if args.tracking:
                record_tracking_pass(
                    mlflow,
                    detector,
                    sequences,
                    settings.edge.tracker,
                    args.threads,
                    variant_name,
                    label,
                )
    model_flag = f" --model-version {args.model_version}" if args.model_version else ""
    logger.info(
        "score and gate on the desktop: python -m mlops_cv.optimize.edge_gate"
        f"{model_flag} --device-label {label}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
