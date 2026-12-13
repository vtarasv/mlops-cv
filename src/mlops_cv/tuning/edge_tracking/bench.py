"""`edge.bench`'s tracking pass with a harness detector, onto the version's record run or a dir.

- ``torch``: the version's ``best.pt`` as variant ``torch-fp32-<imgsz>``, in the /data venv.
- ``ncnn-truefp32``: the published ``ncnn-fp32-<imgsz>`` graph with ncnn's FP16 options off, as
  ``ncnn-truefp32-<imgsz>``, on the edge image's Python.

Commands: docs/tuning/edge-tracking.md.
"""

from __future__ import annotations

import argparse
import json
import logging
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import numpy as np

from mlops_cv.config import get_settings
from mlops_cv.data.visdrone_vid import split_sequences
from mlops_cv.edge import bench
from mlops_cv.edge.tracker import Detector
from mlops_cv.optimize.variants import EDGE, FP32, NCNN, TORCH, Variant
from mlops_cv.startup import exits_on_startup_error
from mlops_cv.tracking import champion, client, edge_record
from mlops_cv.tracking.resolve import download, ncnn_artifacts, record_run_id

logger = logging.getLogger(__name__)

TORCH_DETECTOR, TRUE_FP32_DETECTOR = "torch", "ncnn-truefp32"
TRUE_FP32 = "truefp32"  # a measured precision, never a published variant
TORCH_PACKAGES = ("torch", "ultralytics")  # tagged beside the NCNN side's package tags
WARM_FORWARDS = 5  # untimed: first-call allocations stay out of the pass


class LocalRun:
    """The two mlflow calls `bench.record_tracking_pass` makes, written under ``root`` instead."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def log_dict(self, payload: dict[str, Any], path: str) -> None:
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        (self.root / path).write_text(json.dumps(payload))

    def log_metrics(self, metrics: dict[str, float]) -> None:
        (self.root / "metrics.json").write_text(json.dumps(metrics, indent=1))


def load_detector(name: str, version: Any, threads: int) -> tuple[Detector, str]:
    """The version's detector for ``name`` and the variant its readings go under."""
    imgsz = champion.training_imgsz(version.run_id)
    if name == TORCH_DETECTOR:
        from mlops_cv.tuning.edge_tracking.detectors import TorchDetector

        weights = download(version.source)  # the registered best.pt
        return TorchDetector(weights, imgsz, threads), Variant.of(TORCH, FP32, imgsz).name
    from mlops_cv.tuning.edge_tracking.detectors import TrueFp32Detector

    fp32 = Variant.of(NCNN, FP32, imgsz).name
    model_dir = download(ncnn_artifacts(version.tags, [fp32])[fp32])
    return TrueFp32Detector(model_dir, imgsz, threads), Variant.of(NCNN, TRUE_FP32, imgsz).name


@exits_on_startup_error
def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(message)s")
    p = argparse.ArgumentParser(description="Tracking pass of a harness detector.")
    p.add_argument("--detector", choices=(TORCH_DETECTOR, TRUE_FP32_DETECTOR), required=True)
    p.add_argument("--model-version", default=None, help="edge version (default: the champion)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--sequences", type=int, default=None, help="only the first N test sequences")
    p.add_argument("--out", type=Path, default=None, help="write here, not to the record run")
    p.add_argument("--device-label", default="pi5")
    args = p.parse_args(argv)

    sequences = split_sequences(settings.data.raw_dir, bench.SPLIT)[: args.sequences]
    mlflow = client.connect(settings, experiment=False)
    version = champion.resolve(settings, args.model_version, target=EDGE)
    detector, variant = load_detector(args.detector, version, args.threads)
    blank = np.zeros((1, 3, detector.imgsz, detector.imgsz), np.float32)
    for _ in range(WARM_FORWARDS):
        detector.forward(blank)
    pass_args = (detector, sequences, settings.edge.tracker, args.threads, variant)
    if args.out:
        bench.record_tracking_pass(LocalRun(args.out), *pass_args, args.device_label)
        return 0
    record_run = record_run_id(ncnn_artifacts(version.tags, None).values())
    logger.info(f"v{version.version} {variant} on '{args.device_label}' -> run {record_run}")
    with mlflow.start_run(run_id=record_run):
        if args.detector == TORCH_DETECTOR:
            mlflow.set_tags(
                {
                    edge_record.package_tag(args.device_label, p): package_version(p)
                    for p in TORCH_PACKAGES
                }
            )
        bench.record_tracking_pass(mlflow, *pass_args, args.device_label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
