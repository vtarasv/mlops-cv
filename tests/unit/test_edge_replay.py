"""Replay files: a sequence as one raw I420 file at the camera's frame size, plus its record."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from mlops_cv.config import Settings
from mlops_cv.config.settings import DataSettings, EdgeSettings
from mlops_cv.data.visdrone_vid import Image, sequences_dir
from mlops_cv.edge import replay

SEQ = "uav0000009_03358_v"
# Two flat 16:9 frames: I420 keeps a flat colour, so the decoded frame is the source's.
COLOURS = [(40, 120, 200), (200, 60, 10)]


@pytest.fixture
def raw(tmp_path):
    seq = sequences_dir(tmp_path / "raw", "test") / SEQ
    seq.mkdir(parents=True)
    for i, bgr in enumerate(COLOURS, 1):
        cv2.imwrite(str(seq / f"{i:07d}.jpg"), np.full((90, 160, 3), bgr, np.uint8))
    return tmp_path / "raw"


def test_a_sequence_becomes_one_i420_file_that_decodes_back_to_its_frames(raw, tmp_path) -> None:
    out = tmp_path / "replay"
    record = replay.convert(sequences_dir(raw, "test") / SEQ, out, (32, 18))

    data = replay.yuv_path(out, SEQ).read_bytes()
    assert len(data) == 2 * 32 * 18 * 3 // 2
    frames = np.frombuffer(data, np.uint8).reshape(2, 18 * 3 // 2, 32)
    for i420, bgr in zip(frames, COLOURS, strict=True):
        decoded = cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420)
        assert np.abs(decoded.astype(int) - bgr).max() <= 3  # JPEG and YUV rounding
    assert record == replay.ReplayFile.model_validate_json(replay.record_path(out, SEQ).read_text())
    assert (record.width, record.height, record.source_width, record.source_height) == (
        32,
        18,
        160,
        90,
    )
    assert record.fps == 30.0
    assert record.frames == [f"{SEQ}_0000001.jpg", f"{SEQ}_0000002.jpg"]


def test_main_converts_every_test_sequence_into_the_replay_dir(raw, tmp_path, monkeypatch) -> None:
    settings = Settings(
        data=DataSettings(raw_dir=raw),
        edge=EdgeSettings(replay_dir=tmp_path / "replay", frame_size=(32, 18)),
    )
    monkeypatch.setattr(replay, "get_settings", lambda: settings)
    assert replay.main() == 0
    assert replay.yuv_path(tmp_path / "replay", SEQ).stat().st_size == 2 * 32 * 18 * 3 // 2


def test_main_refuses_missing_sequences_with_the_fix(tmp_path, monkeypatch, caplog) -> None:
    settings = Settings(data=DataSettings(raw_dir=tmp_path))
    monkeypatch.setattr(replay, "get_settings", lambda: settings)
    with caplog.at_level("ERROR"):
        assert replay.main() == 2
    assert "rsync" in caplog.text


GOLDEN_RECORD = (
    '{"sequence":"uav0000009_03358_v","fps":30.0,"width":1280,"height":720,'
    '"source_width":1360,"source_height":765,"frames":["uav0000009_03358_v_0000001.jpg"]}'
)


def test_the_replay_record_is_pinned() -> None:
    """The replay frame source reads these files: their names and record are a contract."""
    from pathlib import Path

    assert replay.yuv_path(Path("/data/replay"), SEQ) == Path(f"/data/replay/{SEQ}.yuv")
    assert replay.record_path(Path("/data/replay"), SEQ) == Path(f"/data/replay/{SEQ}.json")
    record = replay.ReplayFile(
        sequence=SEQ,
        fps=30,
        width=1280,
        height=720,
        source_width=1360,
        source_height=765,
        frames=[f"{SEQ}_0000001.jpg"],
    )
    assert record.model_dump_json() == GOLDEN_RECORD


def test_a_failed_rerun_leaves_no_record_beside_the_truncated_file(raw, tmp_path) -> None:
    """The record marks a complete file: a re-run that fails midway must remove the old one."""
    seq = sequences_dir(raw, "test") / SEQ
    out = tmp_path / "replay"
    replay.convert(seq, out, (32, 18))
    (seq / "0000003.jpg").write_bytes(b"not a jpeg")
    with pytest.raises(ValueError, match="cannot decode"):
        replay.convert(seq, out, (32, 18))
    assert not replay.record_path(out, SEQ).exists()


def test_ground_truth_maps_into_the_replay_frame_by_the_resize() -> None:
    """680 x 382 -> 1280 x 720 scales x by 1280/680 and y by 720/382, for xywh and xyxy alike."""
    boxes = np.array([[68.0, 38.2, 136.0, 76.4], [0.0, 0.0, 680.0, 382.0]])
    got = replay.to_replay_frame(boxes, (680, 382), (1280, 720))
    np.testing.assert_allclose(got, [[128, 72, 256, 144], [0, 0, 1280, 720]])


IMAGE = Image(
    "s_0.jpg",
    Path("s_0.jpg"),
    100,
    100,
    np.array([[0, 0, 10, 10], [50, 50, 10, 10]], float),
    np.array([1, 4]),
    np.array([1, 2]),
    np.zeros((0, 4)),
    "s",
    1,
)


def test_ground_truth_is_resized_into_the_replay_frame() -> None:
    from dataclasses import replace

    image = replace(IMAGE, ignored=np.array([[10, 20, 30, 40]]))
    out = replay.in_replay_frame(image, (200, 50))
    assert (out.width, out.height) == (200, 50)
    np.testing.assert_allclose(out.boxes, [[0, 0, 20, 5], [100, 25, 20, 5]])
    np.testing.assert_allclose(out.ignored, [[20, 10, 60, 20]])
