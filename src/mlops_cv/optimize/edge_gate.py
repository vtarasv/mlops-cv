"""Desktop half of the edge gate: gate device detections, record tracking readings beside it."""

from __future__ import annotations

import argparse
import logging
import posixpath
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from itertools import groupby
from typing import Any

import numpy as np

from mlops_cv.config import Settings, get_settings
from mlops_cv.data import visdrone_vid
from mlops_cv.data.convert_visdrone_vid import YOLO_NAMES
from mlops_cv.data.subset import IMAGES_DIRNAME, stamp_split_yaml
from mlops_cv.edge.replay import in_replay_frame
from mlops_cv.evaluation import track_scores
from mlops_cv.optimize.report import _fmt
from mlops_cv.optimize.variants import EDGE
from mlops_cv.startup import StartupError, exits_on_startup_error
from mlops_cv.tracking import champion, client, edge_record
from mlops_cv.tracking.metric_keys import (
    DETECTOR_RATE,
    FRAME_TO_TRACKS_RATE,
    FRAME_TO_TRACKS_STAGES,
    PRIMARY,
    arrival_gap_key,
    headline_metrics,
    level_time_key,
    metric_key,
    shown_tracking_prefix,
    time_to_track_key,
    time_to_track_matched_key,
    variant_device_latency_prefix,
    variant_device_prefix,
    variant_device_tracking_prefix,
    variant_prefix,
)
from mlops_cv.tracking.resolve import ncnn_artifacts, record_run_id

logger = logging.getLogger(__name__)

# The split the device dumps and the desktop's readings come from.
SPLIT = "test"


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Score a device's NCNN detections dumps on this machine's test split and gate "
        "them against the desktop's readings on the version's record run."
    )
    p.add_argument(
        "--model-version",
        default=None,
        help=f"registered {settings.mlflow.registered_model(EDGE)} version "
        "(default: the champion alias)",
    )
    p.add_argument("--device-label", default="pi5", help="the label the device bench logged under")
    return p


def accuracy_gate(device: float, desktop: float, tolerance_pt: float) -> tuple[float, bool]:
    """Δ = device - desktop mAP50-95 in points, and whether it is within ``tolerance_pt``."""
    delta_pt = 100.0 * (device - desktop)
    return delta_pt, abs(delta_pt) <= tolerance_pt


def device_report(
    model_ref: str,
    label: str,
    variants: Iterable[str],
    metrics: Mapping[str, float],
    tolerance_pt: float,
    versions: Mapping[str, str],
) -> str:
    """``edge/<label>.md``: per-variant desktop vs device accuracy, device latency, gate verdict."""
    lines = [
        f"# Edge report: {label}",
        "",
        f"Model: `{model_ref}`",
        "",
        f"| Variant | Desktop {PRIMARY} | Device {PRIMARY} | Δ pt | P50 ms | P95 ms "
        f"| Gate ±{tolerance_pt} pt |",
        "|---|---|---|---|---|---|---|",
    ]
    for v in variants:
        desktop = metrics[metric_key(variant_prefix(v), PRIMARY)]
        device = metrics[metric_key(variant_device_prefix(v, label), PRIMARY)]
        delta_pt, within = accuracy_gate(device, desktop, tolerance_pt)
        latency = variant_device_latency_prefix(v, label)
        lines.append(
            f"| `{v}` | {_fmt(desktop)} | {_fmt(device)} | {delta_pt:+.2f} "
            f"| {_fmt(metrics.get(metric_key(latency, 'p50_ms')), 2)} "
            f"| {_fmt(metrics.get(metric_key(latency, 'p95_ms')), 2)} "
            f"| {'pass' if within else 'fail'} |"
        )
    lines += ["", "| Package | Version |", "|---|---|"]
    lines += [f"| {pkg} | {ver} |" for pkg, ver in versions.items()]
    return "\n".join(lines) + "\n"


def tracking_readings(
    images: list[visdrone_vid.Image],
    tracks: Mapping[str, np.ndarray],
    prefix: str,
    latency_s: float = 0.0,
) -> dict[str, float]:
    """Track scores and time-to-track (plus ``latency_s``) of ``tracks`` on the frames they hold."""
    scored = [im for im in images if im.name in tracks]
    tracked = [
        visdrone_vid.drop_ignored(np.asarray(tracks[im.name], np.float64), im) for im in scored
    ]
    seconds = track_scores.time_to_track(scored, tracked, visdrone_vid.FPS)
    matched = seconds[~np.isnan(seconds)] + latency_s
    out = track_scores.readings(scored, tracked, prefix)
    out[time_to_track_matched_key(prefix)] = matched.size / seconds.size if seconds.size else 0.0
    if matched.size:  # percentiles over the objects a track ever matched
        out |= {
            time_to_track_key(prefix, f"p{p}"): float(np.percentile(matched, p)) for p in (50, 95)
        }
    return out


def on_screen(
    images: list[visdrone_vid.Image], drawn: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Per frame of the sequences ``drawn`` shows, the tracks on screen: the last shown frame's."""
    shown = {im.sequence for im in images if im.name in drawn}
    held: dict[str, np.ndarray] = {}
    for sequence, frames in groupby(images, key=lambda im: im.sequence):
        if sequence in shown:
            rows = np.zeros((0, 7))  # nothing drawn before the first shown frame
            for im in frames:
                held[im.name] = rows = drawn.get(im.name, rows)
    return held


def shown_readings(frames: list[edge_record.ShownFrame], prefix: str) -> dict[str, float]:
    """A shown record's detector rate, arrival-gap p95 and seconds of video per level."""
    arrival = np.array([f.arrival_s for f in frames])
    on_screen_s = np.diff(arrival)  # each frame shows until the next arrives; the last's is unknown
    out = {
        level_time_key(prefix, level): float(
            on_screen_s[[f.level == level for f in frames[:-1]]].sum()
        )
        for level in sorted({f.level for f in frames})
    }
    if (span := arrival[-1] - arrival[0]) > 0:
        out[metric_key(prefix, DETECTOR_RATE)] = len({f.drawn for f in frames if f.drawn}) / span
    gaps = [f.arrival_s - f.drawn_arrival_s for f in frames if f.drawn_arrival_s is not None]
    if gaps:
        out[arrival_gap_key(prefix, "p95")] = float(np.percentile(gaps, 95))
    return out


def tracking_report(
    model_ref: str, label: str, sources: Mapping[str, str], metrics: Mapping[str, float]
) -> str:
    """``edge/<label>-tracking.md``: each source's (tracks dump, shown record) readings."""

    def cell(key: str, digits: int = 4) -> str:
        return _fmt(metrics.get(key), digits)

    lines = [
        f"# Tracking report: {label}",
        "",
        f"Model: `{model_ref}`. Recorded, not gated.",
        "",
        "| Source | " + " | ".join(track_scores.READINGS) + " | Frames→tracks /s "
        "| Time-to-track p50 s | p95 s | Objects tracked |",
        "|---|" + "---|" * (len(track_scores.READINGS) + 4),
    ]
    for source, p in sources.items():
        share = metrics.get(time_to_track_matched_key(p))
        row = [
            *(
                cell(track_scores.reading_key(p, f), 0 if f == "IDSW" else 4)
                for f in track_scores.READINGS
            ),
            cell(metric_key(p, FRAME_TO_TRACKS_RATE), 2),
            *(cell(time_to_track_key(p, stat), 2) for stat in ("p50", "p95")),
            "—" if share is None else f"{100 * share:.1f} %",
        ]
        lines.append(f"| {source} | {' | '.join(row)} |")
    classes = [(name, field) for name in YOLO_NAMES.values() for field in ("HOTA", "IDF1")]
    lines += [
        "",
        "| Source | " + " | ".join(f"{name} {field}" for name, field in classes) + " |",
        "|---|" + "---|" * len(classes),
    ]
    for source, p in sources.items():
        row = " | ".join(cell(track_scores.reading_key(p, f, c)) for c, f in classes)
        lines.append(f"| {source} | {row} |")
    shown = {s: p for s, p in sources.items() if metric_key(p, DETECTOR_RATE) in metrics}
    if shown:
        levels = range(4)
        lines += [
            "",
            "| Shown record | Detector /s | Arrival gap p95 s | "
            + " | ".join(f"L{n} s" for n in levels)
            + " |",
            "|---|---|---|" + "---|" * len(levels),
        ]
        for source, p in shown.items():
            row = [
                cell(metric_key(p, DETECTOR_RATE), 2),
                cell(arrival_gap_key(p, "p95"), 3),
                *(cell(level_time_key(p, n), 1) for n in levels),
            ]
            lines.append(f"| {source} | {' | '.join(row)} |")
    return "\n".join(lines) + "\n"


def _logged(reg: Any, run_id: str, path: str) -> bool:
    return path in {a.path for a in reg.list_artifacts(run_id, posixpath.dirname(path))}


def tracking_sources(reg: Any, run_id: str, label: str) -> tuple[list[str], list[str]]:
    """The variants with a tracks dump on the run and the names of its shown records."""
    variants = [
        posixpath.basename(d.path)
        for d in reg.list_artifacts(run_id, edge_record.device_dir(label))
        if d.is_dir
    ]
    dumped = [v for v in variants if _logged(reg, run_id, edge_record.tracks_path(label, v))]
    records = [
        posixpath.basename(a.path).removesuffix(".jsonl")
        for a in reg.list_artifacts(run_id, edge_record.shown_dir(label))
    ]
    return dumped, records


def record_tracking(
    mlflow: Any,
    run_id: str,
    label: str,
    settings: Settings,
    dumped: list[str],
    records: list[str],
    model_ref: str,
    metrics: Mapping[str, float],
) -> None:
    """Score every tracks dump and shown record, log the readings and the tracking report."""
    from mlflow.artifacts import load_dict, load_text

    raw = visdrone_vid.sequences_dir(settings.data.raw_dir, SPLIT)
    if not raw.is_dir():
        logger.warning(f"tracking not scored: no {raw} (DATA__RAW_DIR); see docs/data.md")
        return
    images = visdrone_vid.read_split(
        settings.data.raw_dir, settings.data.subset_dir, SPLIT, clips=True
    )
    names = {im.name for im in images}
    in_replay = [in_replay_frame(im, settings.edge.frame_size) for im in images]

    def dump(variant: str, prefix: str) -> dict[str, float]:
        tracks = edge_record.tracks_from_payload(
            load_dict(f"runs:/{run_id}/{edge_record.tracks_path(label, variant)}")
        )
        if missing := names - tracks.keys():
            raise ValueError(
                f"the tracks dump covers {len(names) - len(missing)} of {len(names)} {SPLIT} frames"
            )
        timings = edge_record.TrackingTimings.model_validate(
            load_dict(f"runs:/{run_id}/{edge_record.timings_path(label, variant)}")
        )
        per_frame_ms = np.sum([timings.stages_ms[s] for s in FRAME_TO_TRACKS_STAGES], axis=0)
        latency_s = float(np.percentile(per_frame_ms, 95)) / 1000
        return tracking_readings(images, tracks, prefix, latency_s)

    def shown(name: str, prefix: str) -> dict[str, float]:
        frames = edge_record.read_shown(
            load_text(f"runs:/{run_id}/{edge_record.shown_path(label, name)}")
        )
        out = shown_readings(frames, prefix)
        drawn = edge_record.shown_tracks(frames)
        if not drawn.keys() & names:
            logger.info(
                f"shown record {name}: no {SPLIT}-split frames (a camera run), tracks not scored"
            )
            return out
        return out | tracking_readings(in_replay, on_screen(in_replay, drawn), prefix)

    jobs: list[tuple[str, str, Callable[[str], dict[str, float]]]] = [
        (f"`{v}`", variant_device_tracking_prefix(v, label), partial(dump, v)) for v in dumped
    ] + [(f"shown `{n}`", shown_tracking_prefix(label, n), partial(shown, n)) for n in records]
    sources: dict[str, str] = {}
    logged: dict[str, float] = {}
    for source, prefix, score in jobs:
        try:
            readings = score(prefix)
        except Exception:
            logger.exception(f"{source}: tracking readings not recorded (not gated)")
            continue
        mlflow.log_metrics(readings)
        sources[source] = prefix
        logged |= readings
        hota, idf1 = (
            _fmt(readings.get(track_scores.reading_key(prefix, f))) for f in ("HOTA", "IDF1")
        )
        logger.info(f"{source}: HOTA {hota}, IDF1 {idf1} on {label} (recorded, not gated)")
    mlflow.log_text(
        tracking_report(model_ref, label, sources, {**metrics, **logged}),
        edge_record.tracking_report_path(label),
    )


@exits_on_startup_error
def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(message)s")
    args = build_parser(settings).parse_args(argv)
    label = args.device_label
    tolerance = settings.optimize.device_tolerance_pt

    subset = settings.data.subset_dir
    if not (subset / IMAGES_DIRNAME / SPLIT).is_dir():
        raise StartupError(
            f"no {SPLIT} split under {subset} (DATA__SUBSET_DIR) — run `make ingest`"
        )
    data_yaml = stamp_split_yaml(settings.data.dataset_yaml, subset, SPLIT)

    mlflow = client.connect(settings, experiment=False)
    from mlflow.artifacts import load_dict

    from mlops_cv.evaluation.score_detections import score

    version = champion.resolve(settings, args.model_version, target=EDGE)
    selected = ncnn_artifacts(version.tags, None)
    if not selected:
        raise StartupError(
            f"version {version.version} advertises no NCNN artifacts — run `make optimize` first"
        )
    record_run = record_run_id(selected.values())
    run = mlflow.get_run(record_run)
    desktop = run.data.metrics
    if missing := [v for v in selected if metric_key(variant_prefix(v), PRIMARY) not in desktop]:
        raise StartupError(
            f"run {record_run} has no desktop {PRIMARY} for {', '.join(missing)} — "
            "re-run `make optimize` for this version"
        )
    reg = client.registry(settings)
    dumps = {v: edge_record.detections_path(label, v) for v in selected}
    if missing := [v for v, path in dumps.items() if not _logged(reg, record_run, path)]:
        raise StartupError(
            f"run {record_run} has no '{label}' detections for {', '.join(missing)} — run "
            f"`python -m mlops_cv.edge.bench --device-label {label}` on the device first"
        )
    dumped, records = tracking_sources(reg, record_run, label)

    failed: list[str] = []
    readings = dict(desktop)
    with mlflow.start_run(run_id=record_run):
        for variant_name, path in dumps.items():
            dump = load_dict(f"runs:/{record_run}/{path}")
            metrics = score(edge_record.from_payload(dump), data_yaml, SPLIT)
            prefix = variant_device_prefix(variant_name, label)
            accuracy = headline_metrics(metrics.box, prefix=prefix)
            on_device = accuracy[metric_key(prefix, PRIMARY)]
            on_desktop = desktop[metric_key(variant_prefix(variant_name), PRIMARY)]
            delta_pt, within = accuracy_gate(on_device, on_desktop, tolerance)
            logged = accuracy | {metric_key(prefix, f"delta_{PRIMARY}_pt"): delta_pt}
            mlflow.log_metrics(logged)
            readings |= logged
            reading = (
                f"{variant_name}: {PRIMARY} {on_device:.4f} on {label} vs {on_desktop:.4f} on the "
                f"desktop (Δ {delta_pt:+.2f} pt)"
            )
            logger.info(reading)
            if not within:
                failed.append(reading)
        model_ref = f"models:/{settings.mlflow.registered_model(EDGE)}/{version.version}"
        report = device_report(
            model_ref,
            label,
            selected,
            readings,
            tolerance,
            edge_record.package_versions(run.data.tags, label),
        )
        mlflow.log_text(report, edge_record.report_path(label))
        if failed:
            logger.error(
                f"accuracy gap beyond ±{tolerance} pt, {edge_record.measured_tag(label)} not "
                f"set: {'; '.join(failed)}"
            )
        else:
            mlflow.set_tag(edge_record.measured_tag(label), "true")
        # after the verdict: tracking readings never move it, not even by failing
        if dumped or records:
            try:
                record_tracking(
                    mlflow, record_run, label, settings, dumped, records, model_ref, readings
                )
            except Exception:
                logger.exception("tracking readings not recorded (not gated)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
