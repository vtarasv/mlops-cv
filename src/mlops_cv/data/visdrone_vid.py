"""Raw VisDrone-VID at full rate with track ids and ignored regions, which ingestion drops."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from mlops_cv.data.convert_visdrone_vid import CATEGORY_COL, CLASS_MERGE, FRAME_COL
from mlops_cv.data.subset import (
    MANIFEST_FILENAME,
    frame_name,
    image_relpath,
    manifest_rows,
    raw_split_dir,
)
from mlops_cv.startup import StartupError

IGNORED_CATEGORY = 0
BOX_COLS = slice(2, 6)  # left, top, width, height
TRACK_COL = 1  # target_id
# The toolkit drops a box when at least this share of its w*h lies inside the ignored regions.
IGNORED_SHARE = 0.5
# VID publishes no frame rate; every sequence is played at this one (configs/demo_clips.yaml too).
FPS = 30.0


@dataclass(frozen=True)
class Image:
    """One frame's ground truth, boxes as ``(n, 4)`` xywh source pixels."""

    name: str  # unique across sequences
    path: Path
    width: int
    height: int
    boxes: np.ndarray  # categories 1-10 only
    categories: np.ndarray  # raw category per box
    track_ids: np.ndarray  # VID's target_id per box
    ignored: np.ndarray  # the frame's ignored regions
    sequence: str
    frame: int  # 1-based, as VID numbers it


def read_sequence(
    seq_dir: Path, annotation_path: Path, wanted: Collection[int] | None = None
) -> list[Image]:
    """The ``wanted`` frames of one sequence (default: all), in frame order."""
    paths = {int(p.stem): p for p in seq_dir.glob("*.jpg")}
    rows = np.loadtxt(annotation_path, delimiter=",", usecols=range(10), ndmin=2, dtype=np.int64)
    with PILImage.open(paths[min(paths)]) as im:  # one size per sequence, as the toolkit reads it
        width, height = im.size
    images = []
    for f in sorted(paths if wanted is None else set(wanted) & paths.keys()):
        frame = rows[rows[:, FRAME_COL] == f]
        category = frame[:, CATEGORY_COL]
        scored = np.isin(category, list(CLASS_MERGE))
        images.append(
            Image(
                name=f"{frame_name(seq_dir.name, f)}.jpg",
                path=paths[f],
                width=width,
                height=height,
                boxes=frame[scored, BOX_COLS].astype(float),
                categories=category[scored],
                track_ids=frame[scored, TRACK_COL],
                ignored=frame[category == IGNORED_CATEGORY, BOX_COLS],
                sequence=seq_dir.name,
                frame=f,
            )
        )
    return images


def sequences_dir(raw_dir: Path, split: str) -> Path:
    """The directory holding one raw split's sequences, one JPEG directory each."""
    return raw_dir / raw_split_dir(split) / "sequences"


def split_sequences(raw_dir: Path, split: str) -> list[Path]:
    """One raw split's sequence directories, in name order; none is a startup error."""
    root = sequences_dir(raw_dir, split)
    sequences = sorted(p for p in root.glob("*") if p.is_dir())
    if not sequences:
        raise StartupError(
            f"no {split} sequences in {root} (DATA__RAW_DIR) — rsync them from the desktop, "
            "see 'Set up the Pi' in docs/edge.md"
        )
    return sequences


def subset_frames(subset_dir: Path, split: str) -> dict[str, list[int]]:
    """``{sequence: frame indices}`` of one subset split, from its manifest."""
    with (subset_dir / MANIFEST_FILENAME).open(encoding="utf-8") as f:
        rows = manifest_rows(f)
    frames: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        if row["split"] == split:
            frames[row["sequence"]].append(int(row["frame_index"]))
    return dict(frames)


def read_split(raw_dir: Path, subset_dir: Path, split: str, clips: bool = False) -> list[Image]:
    """A subset split's frames, linked to the subset's images, ground truth through the rule.

    With ``clips``, every raw frame of the split's sequences instead, at their raw paths.
    """
    root = raw_dir / raw_split_dir(split)
    images = []
    for seq, wanted in sorted(subset_frames(subset_dir, split).items()):
        frames = None if clips else wanted
        annotations = root / "annotations" / f"{seq}.txt"
        for im in read_sequence(sequences_dir(raw_dir, split) / seq, annotations, frames):
            path = im.path if clips else subset_dir / image_relpath(split, Path(im.name).stem)
            images.append(scored(replace(im, path=path)))
    return images


def outside_ignored(boxes: np.ndarray, ignored: np.ndarray, width: int, height: int) -> np.ndarray:
    """``dropObjectsInIgr.m``: keep a box unless half its w*h lies in the union of ``ignored``.

    Both are ``(n, 4)`` xywh. The toolkit's 1-based inclusive pixel ranges and its rounding
    (half away from zero) are kept, and the denominator is the box's own unclipped area.
    """
    keep = np.ones(len(boxes), bool)
    if not len(boxes) or not len(ignored):
        return keep
    union = np.zeros((height, width), np.uint8)
    for x, y, w, h in np.maximum(1, ignored).astype(int):
        union[y - 1 : min(height, y + h), x - 1 : min(width, x + w)] = 1
    for i, (x, y, w, h) in enumerate(np.maximum(1, np.floor(boxes + 0.5)).astype(int)):
        x, y = min(width, x), min(height, y)
        covered = union[y : min(height, y + h), x : min(width, x + w)].sum()
        keep[i] = covered / (w * h) < IGNORED_SHARE
    return keep


def scored(image: Image) -> Image:
    """``image`` with the ground truth the ignored-region rule drops removed."""
    keep = outside_ignored(image.boxes, image.ignored, image.width, image.height)
    return replace(
        image,
        boxes=image.boxes[keep],
        categories=image.categories[keep],
        track_ids=image.track_ids[keep],
    )


def drop_ignored(rows: np.ndarray, image: Image) -> np.ndarray:
    """Predicted ``rows`` (x1 y1 x2 y2 ...) without those the ignored-region rule drops."""
    xywh = np.column_stack([rows[:, :2], rows[:, 2:4] - rows[:, :2]])
    return rows[outside_ignored(xywh, image.ignored, image.width, image.height)]


def drop_all_ignored(
    detections: Mapping[str, np.ndarray], images: list[Image]
) -> dict[str, np.ndarray]:
    """``{frame file name: rows}`` through the rule, for every image."""
    return {im.name: drop_ignored(detections[im.name], im) for im in images}


def merged(categories: np.ndarray) -> np.ndarray:
    return np.array([CLASS_MERGE[int(c)] for c in categories], int)
