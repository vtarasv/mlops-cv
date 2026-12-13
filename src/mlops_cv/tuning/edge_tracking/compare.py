"""Paired-bootstrap Δ HOTA and Δ IDF1 of two tracks dumps: candidate minus baseline."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from mlops_cv.config import get_settings
from mlops_cv.data import visdrone_vid
from mlops_cv.edge.bench import SPLIT
from mlops_cv.evaluation import track_scores
from mlops_cv.startup import exits_on_startup_error
from mlops_cv.tracking import client, edge_record

logger = logging.getLogger(__name__)


def load_tracks(ref: str) -> dict[str, np.ndarray]:
    """A tracks dump from a ``runs:/`` artifact URI or a local file (a harness ``--out``)."""
    if ref.startswith("runs:/"):
        from mlflow.artifacts import load_dict

        return edge_record.tracks_from_payload(load_dict(ref))
    return edge_record.tracks_from_payload(json.loads(Path(ref).read_text()))


def deltas(
    images: list[visdrone_vid.Image],
    baseline: Mapping[str, np.ndarray],
    candidate: Mapping[str, np.ndarray],
    resamples: int,
) -> dict[str, tuple[float, float, float]]:
    """``{HOTA, IDF1: (Δ, 2.5 %, 97.5 %)}`` over the sequences both dumps cover."""

    def results(tracks: Mapping[str, np.ndarray]) -> dict:
        scored = [im for im in images if im.name in tracks]
        tracked = [
            visdrone_vid.drop_ignored(np.asarray(tracks[im.name], np.float64), im) for im in scored
        ]
        return track_scores.class_sequences(scored, tracked)

    return track_scores.paired_bootstrap(results(baseline), results(candidate), resamples=resamples)


@exits_on_startup_error
def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", help="tracks.json: runs:/<run>/edge/<label>/<variant>/... or a path")
    p.add_argument("candidate", help="the same, for the step after the baseline")
    p.add_argument("--resamples", type=int, default=1000)
    args = p.parse_args(argv)

    if any(ref.startswith("runs:/") for ref in (args.baseline, args.candidate)):
        client.connect(settings, experiment=False)
    images = visdrone_vid.read_split(
        settings.data.raw_dir, settings.data.subset_dir, SPLIT, clips=True
    )
    result = deltas(images, load_tracks(args.baseline), load_tracks(args.candidate), args.resamples)
    for field, (delta, lo, hi) in result.items():
        logger.info(f"Δ {field} {100 * delta:+.2f} pt [{100 * lo:+.2f}, {100 * hi:+.2f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
