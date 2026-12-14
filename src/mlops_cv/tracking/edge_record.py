"""What the edge device leaves on the record run for the desktop gate, and what the gate sets.

The device logs detections and tracks dumps, the per-shown-frame record and its package-version
tags; the desktop reads them back and, on a pass, sets the measured tag. Both halves build these
names and payloads only through here.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import IntEnum

import numpy as np
from pydantic import BaseModel

from mlops_cv.tracking.metric_keys import OPTIMIZE_PREFIX


def device_dir(label: str) -> str:
    """The run-artifact directory holding one device's dumps, one subdirectory per variant."""
    return f"edge/{label}"


def detections_path(label: str, variant: str) -> str:
    """The run-artifact path of one variant's dump from one device."""
    return f"{device_dir(label)}/{variant}/detections.json"


def tracks_path(label: str, variant: str) -> str:
    """The run-artifact path of one variant's tracks dump from one device."""
    return f"{device_dir(label)}/{variant}/tracks.json"


def timings_path(label: str, variant: str) -> str:
    """The run-artifact path of one variant's tracking-pass timings from one device."""
    return f"{device_dir(label)}/{variant}/timings.json"


def packages_path(label: str, variant: str) -> str:
    """The run-artifact path of the package versions one variant's readings were taken with."""
    return f"{device_dir(label)}/{variant}/packages.json"


def shown_dir(label: str) -> str:
    """The run-artifact directory holding one device's per-shown-frame records."""
    return f"{device_dir(label)}/shown"


def shown_path(label: str, name: str) -> str:
    """The run-artifact path of one live run's per-shown-frame record (JSON lines)."""
    return f"{shown_dir(label)}/{name}.jsonl"


def report_path(label: str) -> str:
    """The run-artifact path of the gate's per-device report."""
    return f"{device_dir(label)}.md"


def tracking_report_path(label: str) -> str:
    """The run-artifact path of the gate's per-device tracking report."""
    return f"{device_dir(label)}-tracking.md"


def to_payload(detections: Mapping[str, np.ndarray]) -> dict[str, list[list[float]]]:
    """``{frame file name: (n, 6|7) rows}`` -> the JSON-ready dump, full float32 precision."""
    return {name: np.asarray(rows, np.float32).tolist() for name, rows in detections.items()}


def from_payload(payload: Mapping[str, list[list[float]]]) -> dict[str, np.ndarray]:
    """The dump read back: ``{frame file name: (n, 6) x1 y1 x2 y2 conf cls}``, source pixels."""
    return {name: np.asarray(rows, np.float32).reshape(-1, 6) for name, rows in payload.items()}


def tracks_from_payload(payload: Mapping[str, list[list[float]]]) -> dict[str, np.ndarray]:
    """The tracks dump read back: ``{frame file name: (n, 7) x1 y1 x2 y2 conf cls track_id}``."""
    return {name: np.asarray(rows, np.float32).reshape(-1, 7) for name, rows in payload.items()}


class ThermalSample(BaseModel):
    """One 1 Hz reading during a tracking pass."""

    t_s: float  # since the pass started
    temp_c: float  # SoC
    arm_mhz: float


class TrackingTimings(BaseModel):
    """One tracking pass: per-frame ms per stage, in the tracks dump's frame order, and thermals."""

    threads: int
    stages_ms: dict[str, list[float]]
    thermal: list[ThermalSample]


class Level(IntEnum):
    """The degradation level, recorded per shown frame and shown on the status line."""

    NORMAL = 0
    REDUCED_DETECTOR = 1  # the fallback line
    TRACKING_DOWN = 2
    CAMERA_LOST = 3

    @property
    def label(self) -> str:
        """As the operator reads it, e.g. ``L1 reduced detector``."""
        return f"L{self.value} {self.name.lower().replace('_', ' ')}"


class ShownFrame(BaseModel):
    """One frame the operator was shown, with the tracks drawn into it: one record line."""

    frame: str  # replay: the frame file name; camera: its frame number
    arrival_s: float  # the frame's monotonic arrival stamp
    drawn: str | None = None  # the processed frame whose tracks were drawn; None: no boxes
    drawn_arrival_s: float | None = None
    tracks: list[list[float]] = []  # the drawn x1 y1 x2 y2 conf cls track_id rows
    line: str | None = None  # the model line that made the drawn tracks, e.g. yolo26n@640
    level: Level


def shown_line(frame: ShownFrame) -> str:
    """One frame's line of the per-shown-frame record, as ``read_shown`` reads it back."""
    return frame.model_dump_json() + "\n"


def read_shown(text: str) -> list[ShownFrame]:
    """A per-shown-frame record read back, one ``ShownFrame`` per line, in showing order."""
    return [ShownFrame.model_validate_json(line) for line in text.splitlines() if line]


def shown_tracks(frames: list[ShownFrame]) -> dict[str, np.ndarray]:
    """``{shown frame: (n, 7) drawn rows}``; a frame shown twice keeps its last showing."""
    return {f.frame: np.asarray(f.tracks, np.float64).reshape(-1, 7) for f in frames}


def package_tag(label: str, package: str) -> str:
    """The run tag holding one device package's version: ``optimize.<label>.<package>``."""
    return f"{OPTIMIZE_PREFIX}.{label}.{package}"


def package_versions(tags: Mapping[str, str], label: str) -> dict[str, str]:
    """The device's package versions, read back from the run's tags."""
    prefix = package_tag(label, "")
    return {key.removeprefix(prefix): v for key, v in tags.items() if key.startswith(prefix)}


def threads_tag(label: str) -> str:
    """The run tag holding the thread count the device's last bench ran its detector at."""
    return f"{OPTIMIZE_PREFIX}.threads.{label}"


def measured_tag(label: str) -> str:
    """Set by the desktop gate once every variant's device reading is within tolerance."""
    return f"{OPTIMIZE_PREFIX}.measured.{label}"
