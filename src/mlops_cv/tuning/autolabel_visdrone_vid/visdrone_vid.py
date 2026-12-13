"""The VisDrone-rule splits and their detection scores.

Each VisDrone-rule split (``images/<split>-visdrone-rule``, labels alongside) links the subset
split's frames and keeps only the ground truth the rule keeps; labeling trials score against it.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from mlops_cv.data.subset import (
    IMAGES_DIRNAME,
    image_relpath,
    label_relpath,
    stamp_split_yaml,
)
from mlops_cv.data.visdrone_vid import Image, merged, read_split
from mlops_cv.startup import exits_on_startup_error

if TYPE_CHECKING:
    from mlops_cv.config import Settings

logger = logging.getLogger(__name__)

# The subset splits labeling trials score on; test is read once, by YOLO, at the end.
LABEL_SPLITS = ("train", "val")
RULE_SPLITS = (*LABEL_SPLITS, "test")
# The labeler's auto-labels on the subset's train frames, through the rule (``autolabels.py``).
AUTOLABEL_SPLIT = "train-autolabels"
# mAP at IoU 0.75, reported beside a labeling trial's mAP50-95.
MAP75 = "mAP75"
# The confidence at the validator's max-F1 point, where it reads P and R.
CONF_AT_MAX_F1 = "conf_at_max_F1"
# Where P and R read at a fixed confidence (a labeling config's floor) live under a prefix.
AT_FLOOR = "at_floor"


def visdrone_rule_split(split: str) -> str:
    """The split's copy under VisDrone's ignored-region rule, e.g. ``train-visdrone-rule``."""
    return f"{split}-visdrone-rule"


def readings(
    detections: Mapping[str, np.ndarray],
    data_yaml: Path,
    split: str,
    prefix: str,
    frames: Collection[str] | None = None,
    floor: float | None = None,
) -> dict[str, float]:
    """``common.readings`` plus mAP75 and the max-F1 confidence; with ``floor``, P and R there."""
    from ultralytics.utils.metrics import smooth

    from mlops_cv.evaluation.score_detections import score_with_ap_small
    from mlops_cv.tracking.metric_keys import (
        MAP_SMALL,
        PRIMARY,
        headline_metrics,
        metric_key,
        per_class_metrics,
    )

    # ``common.readings``' keys, assembled here: the extras need the validator's metrics.
    metrics, ap_s = score_with_ap_small(detections, data_yaml, split, frames)
    box = metrics.box
    # ultralytics' own max-F1 index (``ap_per_class``), mapped onto its confidence axis.
    conf = float(box.px[smooth(box.f1_curve.mean(0), 0.1).argmax()]) if len(box.f1_curve) else 0.0
    at_floor: dict[str, float] = {}
    if floor is not None and len(box.p_curve):
        i = np.abs(box.px - floor).argmin()
        at = metric_key(prefix, AT_FLOOR)
        at_floor = {
            metric_key(at, "precision"): float(box.p_curve[:, i].mean()),
            metric_key(at, "recall"): float(box.r_curve[:, i].mean()),
        }
    return (
        headline_metrics(box, prefix=prefix)
        | {metric_key(prefix, MAP75): float(box.map75), metric_key(prefix, MAP_SMALL): ap_s}
        | {metric_key(prefix, CONF_AT_MAX_F1): conf}
        | per_class_metrics(
            metrics.maps,
            metrics.ap_class_index,
            metrics.names,
            prefix=metric_key(prefix, PRIMARY),
        )
        | at_floor
    )


def yolo_lines(image: Image) -> list[str]:
    """Merged-class YOLO lines, the box corners clipped to the image."""
    x1, y1 = image.boxes[:, 0], image.boxes[:, 1]
    x2, y2 = x1 + image.boxes[:, 2], y1 + image.boxes[:, 3]
    x1, x2 = np.clip([x1, x2], 0, image.width) / image.width
    y1, y2 = np.clip([y1, y2], 0, image.height) / image.height
    return [
        f"{c} {(a + b) / 2:.6f} {(t + u) / 2:.6f} {b - a:.6f} {u - t:.6f}"
        for c, a, t, b, u in zip(merged(image.categories), x1, y1, x2, y2, strict=True)
        if b > a and u > t
    ]


def rule_yaml(settings: Settings, split: str) -> Path:
    """The stamped dataset YAML naming only ``split``'s VisDrone-rule copy (scored as ``val``)."""
    subset_dir = settings.data.subset_dir.resolve()
    return stamp_split_yaml(settings.data.dataset_yaml, subset_dir, visdrone_rule_split(split))


def write_split(subset_dir: Path, split: str, source: str, labels: Mapping[str, list[str]]) -> None:
    """Write ``split``: a link to each ``source`` frame named in ``labels``, with its YOLO lines."""
    images_dir = (subset_dir / image_relpath(split, "x")).parent
    labels_dir = (subset_dir / label_relpath(split, "x")).parent
    for out in images_dir, labels_dir:
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
    labels_dir.with_suffix(".cache").unlink(missing_ok=True)
    for name, lines in labels.items():
        # One relative link per file: ultralytics resolves a linked split directory.
        (images_dir / name).symlink_to(Path("..") / source / name)
        label = subset_dir / label_relpath(split, Path(name).stem)
        label.write_text("".join(f"{x}\n" for x in lines))


def build_rule_split(raw_dir: Path, subset_dir: Path, split: str) -> tuple[int, int]:
    """Write ``split``'s VisDrone-rule copy -> (ground-truth boxes kept, boxes the rule drops)."""
    labels, total = {}, 0
    for im in read_split(raw_dir, subset_dir, split):
        labels[im.name] = yolo_lines(im)
        text = (subset_dir / label_relpath(split, Path(im.name).stem)).read_text(encoding="utf-8")
        total += len(text.splitlines())
    write_split(subset_dir, visdrone_rule_split(split), split, labels)
    kept = sum(map(len, labels.values()))
    return kept, total - kept


@exits_on_startup_error
def main(argv: list[str] | None = None) -> int:
    from mlops_cv.config import get_settings

    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(message)s")
    subset_dir = settings.data.subset_dir
    for split in RULE_SPLITS:
        kept, dropped = build_rule_split(settings.data.raw_dir, subset_dir, split)
        rule = subset_dir / IMAGES_DIRNAME / visdrone_rule_split(split)
        logger.info(f"{split}: {kept} boxes kept, {dropped} dropped by the rule -> {rule}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
