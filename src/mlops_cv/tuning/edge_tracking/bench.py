"""`edge.bench`'s tracking pass with a harness detector, onto the record run or under ``--out``."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import numpy as np

from mlops_cv.config import Settings, get_settings
from mlops_cv.data.visdrone_vid import split_sequences
from mlops_cv.edge import bench as edge_bench
from mlops_cv.edge.runtime import NcnnDetector
from mlops_cv.edge.tracker import Detector
from mlops_cv.optimize.variants import EDGE, FP32, NCNN, TORCH, Variant, served_variant
from mlops_cv.startup import exits_on_startup_error
from mlops_cv.tracking import champion, client, edge_record
from mlops_cv.tracking.resolve import download, ncnn_artifacts, record_run_id
from mlops_cv.tuning.edge_tracking.detectors import TorchDetector, TrueFp32Detector

logger = logging.getLogger(__name__)

TORCH_DETECTOR, TRUE_FP32_DETECTOR, SERVED_DETECTOR = "torch", "ncnn-truefp32", "ncnn-served"
DETECTORS = (TORCH_DETECTOR, TRUE_FP32_DETECTOR, SERVED_DETECTOR)
TRUE_FP32 = "truefp32"  # a measured precision, never a published variant
# What moves a reading; the torch venv and the edge image hold different builds of each.
PACKAGES = (
    "torch",
    "ultralytics",
    "ncnn",
    "numpy",
    "opencv-python",
    "opencv-python-headless",
    "scipy",
    "supervision",
    "trackers",
)
WARM_FORWARDS = 5  # untimed: first-call allocations stay out of the pass


class LocalRun:
    """The two mlflow calls `edge.bench.record_tracking_pass` makes, written under ``root``."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def log_dict(self, payload: dict[str, Any], path: str) -> None:
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        (self.root / path).write_text(json.dumps(payload))

    def log_metrics(self, metrics: dict[str, float]) -> None:
        (self.root / "metrics.json").write_text(json.dumps(metrics, indent=1))


def installed_packages() -> dict[str, str]:
    """The installed ``PACKAGES`` and the loaded OpenCV, with their versions."""
    import cv2

    versions = {
        "cv2": cv2.__version__
    }  # the image's OpenCV is a Yocto build with no wheel metadata
    for pkg in PACKAGES:
        with contextlib.suppress(PackageNotFoundError):
            versions[pkg] = package_version(pkg)
    return versions


def load_detector(name: str, version: Any, threads: int) -> tuple[Detector, str]:
    """The version's detector for ``name`` and the variant its readings go under."""
    imgsz = champion.training_imgsz(version.run_id)
    if name == TORCH_DETECTOR:
        weights = download(version.source)  # the registered best.pt
        variant = Variant.of(TORCH, FP32, imgsz)
        return TorchDetector(weights, imgsz, num_threads=threads), variant.name
    true_fp32 = name == TRUE_FP32_DETECTOR
    graph = Variant.of(NCNN, FP32, imgsz) if true_fp32 else served_variant(EDGE, imgsz)
    model_dir = download(ncnn_artifacts(version.tags, [graph.name])[graph.name])
    if true_fp32:
        variant = Variant.of(NCNN, TRUE_FP32, imgsz)
        return TrueFp32Detector(model_dir, imgsz, num_threads=threads), variant.name
    return NcnnDetector(model_dir, imgsz, num_threads=threads), graph.name


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    defaults = edge_bench.build_parser(settings)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--detector", choices=DETECTORS, required=True)
    p.add_argument("--model-version", default=None, help="edge version (default: the champion)")
    p.add_argument("--threads", type=int, default=defaults.get_default("threads"))
    p.add_argument("--sequences", type=int, default=None, help="only the first N (needs --out)")
    p.add_argument("--out", type=Path, default=None, help="write here, not to the record run")
    p.add_argument("--device-label", default=defaults.get_default("device_label"))
    return p


@exits_on_startup_error
def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(message)s")
    p = build_parser(settings)
    args = p.parse_args(argv)
    if args.out is None and args.sequences is not None:
        p.error("--sequences needs --out: the gate scores only dumps of the whole split")
    if args.out is None and args.detector == SERVED_DETECTOR:
        p.error(f"{SERVED_DETECTOR} needs --out: it would overwrite edge.bench's served readings")
    label = args.device_label

    sequences = split_sequences(settings.data.raw_dir, edge_bench.SPLIT)[: args.sequences]
    mlflow = client.connect(settings, experiment=False)
    version = champion.resolve(settings, args.model_version, target=EDGE)
    detector, variant = load_detector(args.detector, version, args.threads)
    blank = np.zeros((1, 3, detector.imgsz, detector.imgsz), np.float32)
    for _ in range(WARM_FORWARDS):
        detector.forward(blank)

    def record(run: Any) -> None:
        run.log_dict(installed_packages(), edge_record.packages_path(label, variant))
        edge_bench.record_tracking_pass(
            run, detector, sequences, settings.edge.tracker, args.threads, variant, label
        )

    if args.out:
        record(LocalRun(args.out))
        return 0
    record_run = record_run_id(ncnn_artifacts(version.tags, None).values())
    logger.info(f"v{version.version} {variant} on '{label}' -> run {record_run}")
    with mlflow.start_run(run_id=record_run):
        if edge_record.measured_tag(label) in mlflow.get_run(record_run).data.tags:
            mlflow.delete_tag(edge_record.measured_tag(label))  # new readings are ungated
        record(mlflow)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
