"""The run-metric key vocabulary: the single author of every metric-key string.

Metric keys are a persistence contract, not just code vocabulary: the promotion gate reads a
champion's *historical* run metrics back by these exact strings, so a renamed key doesn't crash —
it strands every previously recorded model and silently degrades the champion/challenger
comparison to a bootstrap win. Every producer (evaluation, the per-epoch training callback) and
every reader (gate floors, report tables) builds keys through this module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Headline detection metrics, in display order, keyed by the ultralytics ``results.box`` attribute.
HEADLINE_ATTRS: dict[str, str] = {
    "precision": "mp",
    "recall": "mr",
    "mAP50": "map50",
    "mAP50-95": "map",
}

# The primary metric: the one headline reading the champion/challenger comparison branches on.
PRIMARY = "mAP50-95"

# COCO small-object AP (boxes under 32² source pixels), from faster-coco-eval.
MAP_SMALL = "mAP50-95_small"

# The prefix ultralytics' MLflow callback logs per-epoch val metrics under.
TRAIN_PREFIX = "metrics"

OPTIMIZE_PREFIX = "optimize"

# The namespace a data version records its Profile's headline counts under.
DATA_PREFIX = "data"

# The namespace one drift episode is recorded under, on the monitoring record run.
DRIFT_PREFIX = "drift"

# The eval harness's single-configuration latency namespace (``latency/p50_ms`` ...).
LATENCY_PREFIX = "latency"


def metric_key(prefix: str, name: str) -> str:
    """The tracking-run key for one reading: ``{prefix}/{name}``."""
    return f"{prefix}/{name}"


def variant_prefix(variant: str) -> str:
    """The reserved namespace for one Serving variant's readings: ``optimize/<variant>``."""
    return metric_key(OPTIMIZE_PREFIX, variant)


def variant_latency_prefix(variant: str) -> str:
    """Where a variant's latency readings live: ``optimize/<variant>/latency``."""
    return metric_key(variant_prefix(variant), "latency")


def variant_head_latency_prefix(variant: str, head: str) -> str:
    """Where a graph rung's other-head latency lives: ``optimize/<variant>/<head>/latency``."""
    return metric_key(metric_key(variant_prefix(variant), head), "latency")


def variant_device_latency_prefix(variant: str, device_label: str) -> str:
    """Where an on-device harness's latency readings live, beside its accuracy:
    ``optimize/<variant>/device/<label>/latency``."""
    return metric_key(variant_device_prefix(variant, device_label), "latency")


def variant_device_prefix(variant: str, device_label: str) -> str:
    """Where on-device accuracy readings live: ``optimize/<variant>/device/<label>``."""
    return metric_key(metric_key(variant_prefix(variant), "device"), device_label)


def variant_device_tracking_prefix(variant: str, device_label: str) -> str:
    """Where on-device tracking readings live: ``optimize/<variant>/device/<label>/tracking``."""
    return metric_key(variant_device_prefix(variant, device_label), "tracking")


# Under the tracking prefix, beside the scorer's HOTA / IDF1 keys: frames turned into tracks/s.
FRAME_TO_TRACKS_RATE = "frame_to_tracks_per_s"
# The timed stages; decode stays outside the frame-to-tracks rate (a camera sends raw frames).
TRACKING_STAGES = ("decode", "preprocess", "inference", "nms", "tracker")
FRAME_TO_TRACKS_STAGES = TRACKING_STAGES[1:]
# Under a shown record's prefix: distinct processed frames drawn per second of shown video.
DETECTOR_RATE = "detector_per_s"


def time_to_track_key(tracking_prefix: str, stat: str) -> str:
    """One time-to-track statistic: ``<tracking prefix>/time_to_track/<stat>_s``."""
    return metric_key(metric_key(tracking_prefix, "time_to_track"), f"{stat}_s")


def time_to_track_matched_key(tracking_prefix: str) -> str:
    """The share of ground-truth objects a drawn track ever matched: time-to-track's sample."""
    return metric_key(metric_key(tracking_prefix, "time_to_track"), "matched_share")


def arrival_gap_key(shown_prefix: str, stat: str) -> str:
    """Shown frame's arrival minus its drawn frame's: ``<shown prefix>/arrival_gap/<stat>_s``."""
    return metric_key(metric_key(shown_prefix, "arrival_gap"), f"{stat}_s")


def level_time_key(shown_prefix: str, level: int) -> str:
    """Seconds of shown video at one degradation level: ``<shown prefix>/level/L<level>_s``."""
    return metric_key(metric_key(shown_prefix, "level"), f"L{level}_s")


def shown_tracking_prefix(device_label: str, name: str) -> str:
    """Where one shown record's as-seen readings live: ``optimize/device/<label>/shown/<name>``."""
    device = metric_key(metric_key(OPTIMIZE_PREFIX, "device"), device_label)
    return metric_key(metric_key(device, "shown"), name)


def stage_latency_key(variant: str, device_label: str, stage: str, stat: str) -> str:
    """One stage's timing beside the device's latency: ``.../latency/<stage>/<stat>_ms``."""
    return metric_key(variant_device_latency_prefix(variant, device_label), f"{stage}/{stat}_ms")


def variant_speed_prefix(variant: str) -> str:
    """Where a variant's per-stage breakdown lives: ``optimize/<variant>/speed``."""
    return metric_key(variant_prefix(variant), "speed")


def drift_statistic_prefix(statistic: str) -> str:
    """The reserved namespace for one drift statistic's readings: ``drift/<statistic>``."""
    return metric_key(DRIFT_PREFIX, statistic)


DRIFT_EPISODE_METRIC = metric_key(DRIFT_PREFIX, "n_crossed")


def episode_metrics(verdict: Any) -> dict[str, float]:
    """Map one drift verdict to the readings of a single episode step."""
    readings = {
        metric_key(drift_statistic_prefix(statistic), "score"): float(score)
        for statistic, score in verdict.scores.items()
    }
    readings |= {
        metric_key(drift_statistic_prefix(statistic), "threshold"): float(threshold)
        for statistic, threshold in verdict.thresholds.items()
    }
    return readings | {DRIFT_EPISODE_METRIC: float(len(verdict.crossed))}


def data_metrics(counts: Mapping[str, float]) -> dict[str, float]:
    """Map a data version's headline counts to their run-metric keys: ``data/<name>``."""
    return {metric_key(DATA_PREFIX, name): float(value) for name, value in counts.items()}


def headline_metrics(box: Any, prefix: str = "test") -> dict[str, float]:
    """Map an ultralytics ``results.box`` to ``{prefix/precision, recall, mAP50, mAP50-95}``.

    ``box`` is duck-typed (anything exposing ``mp``/``mr``/``map50``/``map``), so callers/tests can
    pass a stub and CI never imports ultralytics.
    """
    return {
        metric_key(prefix, name): float(getattr(box, attr)) for name, attr in HEADLINE_ATTRS.items()
    }


def per_class_metrics(
    maps: Sequence[float] | NDArray,
    ap_class_index: Sequence[int] | NDArray,
    names: Mapping[int, str],
    *,
    prefix: str = metric_key(TRAIN_PREFIX, PRIMARY),
) -> dict[str, float]:
    """Map per-class mAP50-95 to ``{prefix}/<class-name>`` for the classes actually evaluated.

    Iterates ``ap_class_index`` (not ``maps``) on purpose: ``maps`` is class-id-indexed and
    ultralytics back-fills absent classes with the overall mAP.
    """
    return {metric_key(prefix, names[int(c)]): float(maps[int(c)]) for c in ap_class_index}
