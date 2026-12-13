"""The tracking stage: a detector's boxes on one frame -> confirmed tracks, by frame timestamp.

ByteTrack from ``trackers`` (no torch), one instance per merged class, no camera-motion
compensation. Both drivers call ``track``: the bench on every frame, the live application on the
newest one.
"""

from __future__ import annotations

import time
from typing import Protocol

import cv2
import numpy as np

from mlops_cv.config.settings import EdgeTrackerSettings
from mlops_cv.data.convert_visdrone_vid import YOLO_NAMES
from mlops_cv.edge.runtime import decode
from mlops_cv.serving import prepost
from mlops_cv.tracking.metric_keys import TRACKING_STAGES

NMS_IOU = 0.7  # ultralytics predict's
# trackers counts its lost-track buffer in frames at this rate; with timestamps it is buffer / 30 s.
TRACKERS_FPS = 30.0


class Detector(Protocol):
    """A detector graph: ``(1, 3, imgsz, imgsz)`` input -> raw ``(4 + nc, anchors)`` output."""

    imgsz: int

    def forward(self, tensor: np.ndarray) -> np.ndarray: ...


class Tracker:
    """ByteTrack per merged class: rows keep their class, ids are unique across classes."""

    def __init__(self, settings: EdgeTrackerSettings, num_classes: int = len(YOLO_NAMES)) -> None:
        from trackers import ByteTrackTracker

        self.settings = settings
        self._trackers = [
            ByteTrackTracker(
                lost_track_buffer=round(settings.lost_track_s * TRACKERS_FPS),
                frame_rate=TRACKERS_FPS,
                track_activation_threshold=settings.track_activation_threshold,
                minimum_consecutive_frames=settings.minimum_consecutive_frames,
                minimum_iou_threshold=settings.minimum_iou_threshold,
                high_conf_det_threshold=settings.high_conf_det_threshold,
            )
            for _ in range(num_classes)
        ]

    def update(self, detections: np.ndarray, timestamp: float) -> np.ndarray:
        """``(n, 6)`` xyxy/conf/cls at ``timestamp`` s -> ``(m, 7)`` + track id, confirmed only."""
        import supervision as sv

        n = len(self._trackers)
        out = []
        for c, tracker in enumerate(self._trackers):
            mine = detections[detections[:, 5] == c]
            result = tracker.update(
                sv.Detections(
                    xyxy=mine[:, :4].astype(float),
                    confidence=mine[:, 4],
                    class_id=mine[:, 5].astype(int),
                ),
                timestamp=timestamp,
            )
            if result.tracker_id is None or not len(result):
                continue
            kept = result.tracker_id >= 0  # unconfirmed and unmatched rows come back as -1
            ids = result.tracker_id[kept] * n + c
            cols = (result.xyxy[kept], result.confidence[kept], result.class_id[kept], ids)  # type: ignore[index]
            out.append(np.column_stack(cols))
        return np.concatenate(out).astype(np.float32) if out else np.empty((0, 7), np.float32)


def track(
    detector: Detector, tracker: Tracker, frame_bgr: np.ndarray, timestamp: float
) -> tuple[np.ndarray, dict[str, float]]:
    """One BGR frame -> its ``(m, 7)`` tracks in source pixels, and each stage's ms."""
    t0 = time.perf_counter()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = prepost.preprocess(rgb, detector.imgsz)
    t1 = time.perf_counter()
    raw = detector.forward(tensor)
    t2 = time.perf_counter()
    boxes = decode(raw, tracker.settings.conf_floor, NMS_IOU)
    boxes[:, :4] = prepost.scale_boxes(
        boxes[:, :4], (detector.imgsz, detector.imgsz), rgb.shape[:2]
    )
    t3 = time.perf_counter()
    rows = tracker.update(boxes, timestamp)
    t4 = time.perf_counter()
    ms = 1000 * np.diff([t0, t1, t2, t3, t4])
    return rows, dict(zip(TRACKING_STAGES[1:], ms.tolist(), strict=True))  # decode is the caller's
