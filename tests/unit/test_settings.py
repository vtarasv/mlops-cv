"""Unit tests for settings: single .env + OS-env precedence."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from mlops_cv.config.settings import ModelLine, load_settings


def _write(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate from the caller's shell so LOG_LEVEL comes only from each test's inputs."""
    monkeypatch.delenv("LOG_LEVEL", raising=False)


def test_dotenv_values_loaded(tmp_path: Path) -> None:
    _write(tmp_path / ".env", "LOG_LEVEL=DEBUG")
    assert load_settings(base_dir=tmp_path).log_level == "DEBUG"


def test_os_env_overrides_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path / ".env", "LOG_LEVEL=from_file")
    monkeypatch.setenv("LOG_LEVEL", "from_os")
    assert load_settings(base_dir=tmp_path).log_level == "from_os"  # OS env beats .env


def test_nested_data_override_from_os(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA__SUBSET_DIR", "/somewhere/outside/the/repo")
    assert load_settings(base_dir=tmp_path).data.subset_dir == Path("/somewhere/outside/the/repo")


def test_model_defaults_when_no_file(tmp_path: Path) -> None:
    assert load_settings(base_dir=tmp_path).log_level == "INFO"  # empty dir -> model defaults


def test_each_target_serves_its_configured_lines(tmp_path: Path) -> None:
    """The serving configuration: the edge serves n640 with n320 as its fallback line."""
    s = load_settings(base_dir=tmp_path)
    assert s.lines("server") == (ModelLine("yolo26m", 1280),)
    assert s.lines("edge") == (ModelLine("yolo26n", 640), ModelLine("yolo26n", 320))


def test_a_line_is_set_as_model_at_imgsz(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGE__SERVED_LINE", "yolo26s@320")
    monkeypatch.setenv("SERVING__SERVED_LINE", "yolo26s@960")
    s = load_settings(base_dir=tmp_path)
    assert s.lines("edge")[0] == ModelLine("yolo26s", 320)
    assert s.lines("server") == (ModelLine("yolo26s", 960),)


def test_a_line_without_imgsz_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGE__FALLBACK_LINE", "yolo26n")
    with pytest.raises(ValidationError):
        load_settings(base_dir=tmp_path)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("EDGE__SERVED_LINE", "yolo26x@640"),
        ("EDGE__SERVED_LINE", "yolo26n@0"),
        ("EDGE__FALLBACK_LINE", "yolo26n@640"),
    ],
)
def test_a_line_that_cannot_be_trained_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    """An unknown size, no imgsz, or a fallback equal to the served line (two CT chains, one id)."""
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        load_settings(base_dir=tmp_path)


def test_an_empty_line_keeps_the_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compose forwards an unset line as an empty string."""
    monkeypatch.setenv("EDGE__SERVED_LINE", "")
    assert load_settings(base_dir=tmp_path).served_line("edge") == ModelLine("yolo26n", 640)


def test_edge_tracker_and_frame_defaults(tmp_path: Path) -> None:
    """The tracker as measured on VisDrone-VID (0.6 / 0.6 / 0.1, floor 0.25, 1 s); 1280 x 720."""
    edge = load_settings(base_dir=tmp_path).edge
    t = edge.tracker
    assert (t.track_activation_threshold, t.high_conf_det_threshold, t.minimum_iou_threshold) == (
        0.6,
        0.6,
        0.1,
    )
    assert (t.conf_floor, t.minimum_consecutive_frames, t.lost_track_s) == (0.25, 2, 1.0)
    assert edge.frame_size == (1280, 720)
    assert edge.replay_dir == Path("/data/replay")


def test_edge_tracker_and_frame_override_from_os(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EDGE__TRACKER__CONF_FLOOR", "0.1")
    monkeypatch.setenv("EDGE__FRAME_SIZE", "[640, 360]")
    monkeypatch.setenv("EDGE__REPLAY_DIR", "/elsewhere")
    edge = load_settings(base_dir=tmp_path).edge
    assert (edge.tracker.conf_floor, edge.frame_size, edge.replay_dir) == (
        0.1,
        (640, 360),
        Path("/elsewhere"),
    )


def test_a_line_prints_as_it_is_set() -> None:
    assert str(ModelLine("yolo26n", 640)) == "yolo26n@640"
