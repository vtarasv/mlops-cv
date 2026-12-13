"""A session's warm-up: one real frame through a harness detector for N minutes, stats to JSON."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from mlops_cv.config import get_settings
from mlops_cv.data.visdrone_vid import split_sequences
from mlops_cv.edge import bench as edge_bench
from mlops_cv.edge.tracker import Detector
from mlops_cv.optimize.variants import EDGE
from mlops_cv.serving import prepost
from mlops_cv.startup import exits_on_startup_error
from mlops_cv.tracking import champion, client
from mlops_cv.tuning.edge_tracking import bench


def warm_up(detector: Detector, tensor: np.ndarray, seconds: float) -> dict[str, float]:
    """Forward one frame for ``seconds``: forward p50 over all and over the last minute."""
    ms: list[tuple[float, float]] = []
    t0 = time.monotonic()
    while (now := time.monotonic()) - t0 < seconds:
        detector.forward(tensor)
        ms.append((now, 1000 * (time.monotonic() - now)))
    last = [m for t, m in ms if t > ms[-1][0] - 60]
    return {
        "forwards": len(ms),
        "p50_ms": float(np.median([m for _, m in ms])),
        "last_min_p50_ms": float(np.median(last)),
    }


@exits_on_startup_error
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--detector", choices=bench.DETECTORS, required=True)
    p.add_argument("--model-version", required=True)
    p.add_argument("--minutes", type=float, required=True)
    p.add_argument("--out", type=Path, required=True, help="the stats JSON")
    args = p.parse_args(argv)

    settings = get_settings()
    client.connect(settings, experiment=False)
    version = champion.resolve(settings, args.model_version, target=EDGE)
    threads = edge_bench.build_parser(settings).get_default("threads")
    detector, variant = bench.load_detector(args.detector, version, threads)
    sequence = split_sequences(settings.data.raw_dir, edge_bench.SPLIT)[0]
    image = prepost.load_image(min(sequence.glob("*.jpg")))
    stats = warm_up(detector, prepost.preprocess(image, detector.imgsz), 60 * args.minutes)
    args.out.write_text(json.dumps({"variant": variant, **stats}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
