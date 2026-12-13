"""Track scores through TrackEval's MOTChallenge adapter, once per merged class, glue only.

``MotChallenge2DBox`` scores a single class and never filters tracker rows by class, so rows are
split by class before they are written. Both sides arrive already through VisDrone's
ignored-region rule. The classes combine det-averaged: a class absent from a sequence would score
0 in a plain class average.
"""

from __future__ import annotations

import contextlib
import io
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from mlops_cv.data import visdrone_vid
from mlops_cv.data.convert_visdrone_vid import YOLO_NAMES
from mlops_cv.tracking.metric_keys import metric_key

TRACK = "track"
# TrackEval metric -> the fields reported; HOTA's are means over its localisation thresholds.
FIELDS = {"HOTA": ("HOTA", "DetA", "AssA"), "Identity": ("IDF1",), "CLEAR": ("IDSW",)}
READINGS = tuple(field for fields in FIELDS.values() for field in fields)


def reading_key(prefix: str, field: str, class_name: str | None = None) -> str:
    """One reading's key, ``<prefix>[/<class>]/<field>``, for a field of ``READINGS``."""
    if field not in READINGS:
        raise ValueError(f"{field} is not a tracking reading: {', '.join(READINGS)}")
    return metric_key(prefix if class_name is None else metric_key(prefix, class_name), field)


def mot_files(
    images: list[visdrone_vid.Image], tracked: list[np.ndarray]
) -> tuple[dict[tuple[int, str, str], list[str]], dict[str, int]]:
    """``{(class, gt|trk, sequence): MOT lines}`` and ``{sequence: frames}``.

    ``tracked`` holds each frame's ``(n, 7)`` x1 y1 x2 y2 conf class track-id rows. Frames are
    numbered 1.. within the sequence's frames at hand.
    """
    lines: dict[tuple[int, str, str], list[str]] = defaultdict(list)
    seq_info: dict[str, int] = {}
    pairs = zip(images, tracked, strict=True)
    for seq, frames in groupby(pairs, key=lambda pair: pair[0].sequence):
        frames = list(frames)
        if seq in seq_info:
            raise ValueError(f"sequence {seq}'s frames are not contiguous")
        seq_info[seq] = len(frames)
        for t, (im, rows) in enumerate(frames, start=1):
            gt = zip(visdrone_vid.merged(im.categories), im.track_ids, im.boxes, strict=True)
            for c, i, (x, y, w, h) in gt:
                lines[c, "gt", seq].append(f"{t},{i},{x},{y},{w},{h},1,1,1")
            for x1, y1, x2, y2, conf, c, i in rows:
                trk = f"{t},{int(i)},{x1},{y1},{x2 - x1},{y2 - y1},{conf},-1,-1,-1"
                lines[int(c), "trk", seq].append(trk)
    return lines, seq_info


def sequence_results(root: Path, seq_info: dict[str, int], metrics: dict[str, Any]) -> dict:
    """One class's MOT files under ``root`` -> ``{sequence: {metric: TrackEval's result}}``."""
    import trackeval

    dataset = trackeval.datasets.MotChallenge2DBox(
        {
            "GT_FOLDER": str(root / "gt"),
            "TRACKERS_FOLDER": str(root / "trk"),
            "OUTPUT_FOLDER": str(root / "out"),
            "SKIP_SPLIT_FOL": True,
            "SEQ_INFO": seq_info,
            "BENCHMARK": "VisDrone",
            "DO_PREPROC": False,
            "PRINT_CONFIG": False,
        }
    )
    quiet = {"PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False}
    off = {"OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False}
    evaluator = trackeval.Evaluator(quiet | off | {"LOG_ON_ERROR": None})
    with contextlib.redirect_stdout(io.StringIO()):
        res, _ = evaluator.evaluate([dataset], list(metrics.values()))
    by_seq = res["MotChallenge2DBox"]["t"]
    return {seq: by_seq[seq]["pedestrian"] for seq in seq_info}


def _metrics() -> dict[str, Any]:
    import trackeval

    quiet = {"PRINT_CONFIG": False}
    return {
        "HOTA": trackeval.metrics.HOTA(),
        "CLEAR": trackeval.metrics.CLEAR(quiet),
        "Identity": trackeval.metrics.Identity(quiet),
    }


def summary(res: dict[str, Any], prefix: str, class_name: str | None = None) -> dict[str, float]:
    return {
        reading_key(prefix, field, class_name): float(np.mean(res[metric][field]))
        for metric, fields in FIELDS.items()
        for field in fields
    }


def class_sequences(
    images: list[visdrone_vid.Image], tracked: list[np.ndarray]
) -> dict[str, dict[str, dict[str, Any]]]:
    """``{merged class: {sequence: {metric: result}}}``: what every reading is combined from."""
    lines, seq_info = mot_files(images, tracked)
    metrics = _metrics()
    out = {}
    with TemporaryDirectory() as tmp:
        for c, name in YOLO_NAMES.items():
            root = Path(tmp) / name
            for seq in seq_info:
                for path, kind in ((f"gt/{seq}/gt/gt.txt", "gt"), (f"trk/t/data/{seq}.txt", "trk")):
                    (root / path).parent.mkdir(parents=True, exist_ok=True)
                    (root / path).write_text("\n".join(lines.get((c, kind, seq), [])))
            out[name] = sequence_results(root, seq_info, metrics)
    return out


def combine(
    results: dict[str, dict[str, dict[str, Any]]], sequences: list[str], prefix: str = TRACK
) -> dict[str, float]:
    """Readings over ``sequences`` (repeats allowed), by TrackEval's own combiners."""
    metrics = _metrics()
    per_class = {
        name: {
            m: metric.combine_sequences({str(i): seqs[s][m] for i, s in enumerate(sequences)})
            for m, metric in metrics.items()
        }
        for name, seqs in results.items()
    }
    combined = {
        m: metric.combine_classes_det_averaged({c: res[m] for c, res in per_class.items()})
        for m, metric in metrics.items()
    }
    out = summary(combined, prefix)
    for name, res in per_class.items():
        out |= summary(res, prefix, name)
    return out


def readings(
    images: list[visdrone_vid.Image], tracked: list[np.ndarray], prefix: str = TRACK
) -> dict[str, float]:
    """HOTA (DetA, AssA), IDF1 and ID switches, det-averaged and per merged class."""
    results = class_sequences(images, tracked)
    return combine(results, sorted(next(iter(results.values()))), prefix)


def paired_bootstrap(
    baseline: dict[str, dict[str, dict[str, Any]]],
    candidate: dict[str, dict[str, dict[str, Any]]],
    fields: tuple[str, ...] = ("HOTA", "IDF1"),
    resamples: int = 1000,
    seed: int = 0,
) -> dict[str, tuple[float, float, float]]:
    """``{field: (Δ, 2.5 %, 97.5 %)}`` of candidate − baseline on TrackEval's 0-1 scale."""
    sequences = sorted(next(iter(baseline.values())))
    if sequences != sorted(next(iter(candidate.values()))):
        raise ValueError("baseline and candidate were scored on different sequences")
    keys = [metric_key(TRACK, field) for field in fields]

    def deltas(draw: list[str]) -> list[float]:
        cand, base = combine(candidate, draw), combine(baseline, draw)
        return [cand[k] - base[k] for k in keys]

    rng = np.random.default_rng(seed)
    point = deltas(sequences)
    draws = np.array(
        [deltas(list(rng.choice(sequences, len(sequences)))) for _ in range(resamples)]
    )
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {f: (point[i], float(lo[i]), float(hi[i])) for i, f in enumerate(fields)}


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of ``(n, 4)`` and ``(m, 4)`` x1 y1 x2 y2 boxes."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a, area_b = (np.prod(x[:, 2:] - x[:, :2], axis=1) for x in (a, b))
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def time_to_track(
    images: list[visdrone_vid.Image], tracked: list[np.ndarray], fps: float, iou: float = 0.5
) -> np.ndarray:
    """Per ground-truth object, seconds until a drawn track first matches it; NaN for never.

    ``tracked`` holds the rows drawn (the tracker's confirmed tracks). Matching is one-to-one per
    frame, same merged class, best IoU first, at ``iou`` or more.
    """
    first: dict[tuple[str, int, int], int] = {}
    hit: dict[tuple[str, int, int], int] = {}
    for im, rows in zip(images, tracked, strict=True):
        classes = visdrone_vid.merged(im.categories)
        keys = [(im.sequence, int(t), int(c)) for t, c in zip(im.track_ids, classes, strict=True)]
        for key in keys:
            first.setdefault(key, im.frame)
        gt = np.column_stack([im.boxes[:, :2], im.boxes[:, :2] + im.boxes[:, 2:]])
        overlap = _iou(gt, rows[:, :4]) * (classes[:, None] == rows[None, :, 5])
        pairs = np.argwhere(overlap >= iou)
        taken_gt, taken_track = set(), set()
        for g, t in pairs[np.argsort(-overlap[tuple(pairs.T)], kind="stable")]:
            if g not in taken_gt and t not in taken_track:
                taken_gt.add(g)
                taken_track.add(t)
                hit.setdefault(keys[g], im.frame)
    return np.array([(hit[k] - f) / fps if k in hit else np.nan for k, f in first.items()])
