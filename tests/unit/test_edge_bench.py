"""On-device half of the edge gate: the CLI contract and what it leaves on the record run."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mlops_cv.config import Settings
from mlops_cv.config.settings import DataSettings, ModelLine
from mlops_cv.edge import bench
from mlops_cv.edge.bench import build_parser
from mlops_cv.tracking import edge_record
from mlops_cv.tracking.metric_keys import metric_key, variant_device_latency_prefix

TAGS = {
    "optimize.ncnn_fp16_640": "runs:/abc/ncnn/ncnn-fp16-640_ncnn_model",
    "optimize.onnx_640": "runs:/abc/onnx/best_640.onnx",
}


def test_parser_defaults() -> None:
    args = build_parser(Settings()).parse_args([])
    assert args.model_version is None  # champion by default
    assert args.variants is None  # every published NCNN artifact
    assert args.device_label == "pi5"


def test_parser_accepts_explicit_version_and_label() -> None:
    args = build_parser(Settings()).parse_args(
        ["--model-version", "7", "--device-label", "desktop-cpu", "--variants", "ncnn-fp16-320"]
    )
    assert (args.model_version, args.device_label, args.variants) == (
        "7",
        "desktop-cpu",
        "ncnn-fp16-320",
    )


def test_main_refuses_a_missing_test_split_with_the_fix(tmp_path, monkeypatch, caplog) -> None:
    """The same exit-2-with-the-fix contract as every other entrypoint — no assert, no traceback."""
    settings = Settings(data=DataSettings(subset_dir=tmp_path))
    monkeypatch.setattr(bench, "get_settings", lambda: settings)
    with caplog.at_level("ERROR"):
        assert bench.main([]) == 2
    assert "rsync" in caplog.text


def test_pull_model_downloads_the_named_variant_of_the_resolved_version(
    monkeypatch, tmp_path
) -> None:
    versions = {("2", "edge"): SimpleNamespace(tags=TAGS, run_id="train-2")}
    monkeypatch.setattr(bench.client, "connect", lambda settings, experiment: None)
    monkeypatch.setattr(
        bench.champion,
        "resolve",
        lambda settings, version, target, line: versions[version, target],
    )
    monkeypatch.setattr(bench, "download", lambda uri, dst: (uri, dst))
    got = bench.pull_model("2", "ncnn-fp16-640", tmp_path)
    assert got == ("runs:/abc/ncnn/ncnn-fp16-640_ncnn_model", tmp_path)


def test_pull_model_defaults_to_the_served_variant_at_the_training_imgsz(
    monkeypatch, tmp_path
) -> None:
    """The edge champion's own training imgsz picks ncnn-fp16-<imgsz>, never a Settings value."""
    tags = TAGS | {"optimize.ncnn_fp16_1280": "runs:/abc/ncnn/ncnn-fp16-1280_ncnn_model"}
    monkeypatch.setattr(bench.client, "connect", lambda settings, experiment: None)
    monkeypatch.setattr(
        bench.champion,
        "resolve",
        lambda settings, version, target, line: SimpleNamespace(tags=tags, run_id="train-1"),
    )
    monkeypatch.setattr(bench.champion, "training_imgsz", lambda run_id: 1280)
    monkeypatch.setattr(bench, "download", lambda uri, dst: uri)
    assert bench.pull_model(None) == "runs:/abc/ncnn/ncnn-fp16-1280_ncnn_model"


def test_pull_model_resolves_the_given_line_s_champion(monkeypatch, tmp_path) -> None:
    lines = []

    def resolve(settings, version, target, line):
        lines.append(line)
        return SimpleNamespace(tags=TAGS, run_id="train-1")

    monkeypatch.setattr(bench.client, "connect", lambda settings, experiment: None)
    monkeypatch.setattr(bench.champion, "resolve", resolve)
    monkeypatch.setattr(bench, "download", lambda uri, dst: uri)
    bench.pull_model(None, "ncnn-fp16-640", line=ModelLine("yolo26n", 320))
    assert lines == [ModelLine("yolo26n", 320)]


class StubDetector:
    """An ``NcnnDetector`` that records the settings it predicts at."""

    calls: list[dict] = []

    def __init__(self, model_dir: Path, imgsz: int, num_threads: int | None = None) -> None:
        assert imgsz == 640

    def predict(self, image: object, **kwargs: object) -> np.ndarray:
        StubDetector.calls.append(kwargs)
        return np.array([[1, 2, 3, 4, 0.5, 1]], np.float32)


def test_main_dumps_val_settings_detections_times_and_retags(
    tmp_path, monkeypatch, fake_mlflow
) -> None:
    """The dump is at val's settings, latency at predict's; stale gate and package tags go."""
    frames = tmp_path / "images" / "test"
    frames.mkdir(parents=True)
    for name in ("a.jpg", "b.jpg"):
        (frames / name).touch()
    mlflow = fake_mlflow
    mlflow.registry.add_run("abc", {"optimize.measured.pi5": "true", "optimize.pi5.torch": "2.1"})
    settings = Settings(data=DataSettings(subset_dir=tmp_path))
    monkeypatch.setattr(bench, "get_settings", lambda: settings)
    monkeypatch.setattr(bench.client, "connect", lambda settings, experiment: mlflow)
    monkeypatch.setattr(
        bench.champion, "resolve", lambda s, v, target: SimpleNamespace(version="1", tags=TAGS)
    )
    monkeypatch.setattr(bench, "download", lambda uri: tmp_path)
    monkeypatch.setattr(bench, "load_image", lambda path: path)
    monkeypatch.setattr(bench, "NcnnDetector", StubDetector)
    StubDetector.calls = []

    assert bench.main([]) == 0

    payload = mlflow.dicts[edge_record.detections_path("pi5", "ncnn-fp16-640")]
    assert payload == {name: [[1.0, 2.0, 3.0, 4.0, 0.5, 1.0]] for name in ("a.jpg", "b.jpg")}
    assert StubDetector.calls[0] == bench.VAL_SETTINGS
    assert StubDetector.calls[-1] == {}  # timed at predict defaults
    assert metric_key(variant_device_latency_prefix("ncnn-fp16-640", "pi5"), "p50_ms") in (
        mlflow.metrics
    )
    assert sorted(mlflow.deleted) == ["optimize.measured.pi5", "optimize.pi5.torch"]
    assert mlflow.tags["optimize.pi5.numpy"] == np.__version__
    assert mlflow.tags[edge_record.threads_tag("pi5")] == "4"  # every bench records it


@pytest.mark.parametrize("pkg", bench.VERSIONED_PACKAGES)
def test_installed_versions_skip_what_is_not_installed(pkg: str, monkeypatch) -> None:
    from importlib.metadata import PackageNotFoundError

    def version(name: str) -> str:
        if name == pkg:
            raise PackageNotFoundError(name)
        return "1.0"

    monkeypatch.setattr(bench, "package_version", version)
    assert pkg not in bench.installed_versions()
    assert len(bench.installed_versions()) == len(bench.VERSIONED_PACKAGES) - 1


def test_parser_tracking_mode_is_off_by_default_at_four_threads() -> None:
    args = build_parser(Settings()).parse_args([])
    assert (args.tracking, args.threads) == (False, 4)


class TrackingStub(StubDetector):
    """Meets the tracking stage's detector protocol too: one box at the letterbox centre."""

    imgsz = 64
    threads: list[int | None] = []

    def __init__(self, model_dir: Path, imgsz: int, num_threads: int | None = None) -> None:
        TrackingStub.threads.append(num_threads)

    def forward(self, tensor: np.ndarray) -> np.ndarray:
        out = np.zeros((4 + 3, 1), np.float32)
        out[:, 0] = [32, 32, 16, 16, 0.1, 0.9, 0.1]
        return out


def test_tracking_mode_dumps_tracks_stage_timings_and_thermals(
    tmp_path, monkeypatch, fake_mlflow
) -> None:
    """A two-frame sequence: the track is confirmed on the second frame."""
    import cv2

    from mlops_cv.data.visdrone_vid import sequences_dir
    from mlops_cv.tracking.metric_keys import (
        FRAME_TO_TRACKS_RATE,
        FRAME_TO_TRACKS_STAGES,
        TRACKING_STAGES,
        stage_latency_key,
        variant_device_tracking_prefix,
    )

    pytest.importorskip("trackers")
    subset = tmp_path / "subset" / "images" / "test"
    subset.mkdir(parents=True)
    (subset / "a.jpg").touch()
    seq = sequences_dir(tmp_path / "raw", "test") / "uav0000009_03358_v"
    seq.mkdir(parents=True)
    for name in ("0000001.jpg", "0000002.jpg"):
        cv2.imwrite(str(seq / name), np.zeros((32, 64, 3), np.uint8))
    temp, clock = tmp_path / "temp", tmp_path / "clock"
    temp.write_text("47500\n")
    clock.write_text("2400000\n")
    monkeypatch.setattr(bench, "TEMP", temp)
    monkeypatch.setattr(bench, "ARM_CLOCK", clock)
    mlflow = fake_mlflow
    mlflow.registry.add_run("abc", {})
    settings = Settings(data=DataSettings(subset_dir=tmp_path / "subset", raw_dir=tmp_path / "raw"))
    monkeypatch.setattr(bench, "get_settings", lambda: settings)
    monkeypatch.setattr(bench.client, "connect", lambda settings, experiment: mlflow)
    monkeypatch.setattr(
        bench.champion, "resolve", lambda s, v, target: SimpleNamespace(version="1", tags=TAGS)
    )
    monkeypatch.setattr(bench, "download", lambda uri: tmp_path)
    monkeypatch.setattr(bench, "load_image", lambda path: path)
    monkeypatch.setattr(bench, "NcnnDetector", TrackingStub)
    TrackingStub.threads = []

    assert bench.main(["--tracking", "--threads", "3"]) == 0

    variant = "ncnn-fp16-640"
    assert TrackingStub.threads == [3]
    assert mlflow.tags[edge_record.threads_tag("pi5")] == "3"
    assert mlflow.dicts[edge_record.tracks_path("pi5", variant)] == {
        "uav0000009_03358_v_0000001.jpg": [],
        "uav0000009_03358_v_0000002.jpg": [[24.0, 8.0, 40.0, 24.0, 0.8999999761581421, 1.0, 1.0]],
    }
    timings = edge_record.TrackingTimings.model_validate(
        mlflow.dicts[edge_record.timings_path("pi5", variant)]
    )
    assert timings.threads == 3
    assert {s: len(ms) for s, ms in timings.stages_ms.items()} == dict.fromkeys(TRACKING_STAGES, 2)
    assert (timings.thermal[0].temp_c, timings.thermal[0].arm_mhz) == (47.5, 2400.0)
    for stage in TRACKING_STAGES:
        assert stage_latency_key(variant, "pi5", stage, "p95") in mlflow.metrics
    rate = mlflow.metrics[
        metric_key(variant_device_tracking_prefix(variant, "pi5"), FRAME_TO_TRACKS_RATE)
    ]
    total_s = sum(sum(timings.stages_ms[s]) for s in FRAME_TO_TRACKS_STAGES) / 1000
    assert rate == pytest.approx(2 / total_s)  # decode excluded


def test_tracking_mode_refuses_missing_sequences_with_the_fix(
    tmp_path, monkeypatch, caplog
) -> None:
    subset = tmp_path / "images" / "test"
    subset.mkdir(parents=True)
    (subset / "a.jpg").touch()
    settings = Settings(data=DataSettings(subset_dir=tmp_path, raw_dir=tmp_path / "raw"))
    monkeypatch.setattr(bench, "get_settings", lambda: settings)
    with caplog.at_level("ERROR"):
        assert bench.main(["--tracking"]) == 2
    assert "rsync" in caplog.text
