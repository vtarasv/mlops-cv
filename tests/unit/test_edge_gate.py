"""Desktop half of the edge gate: scoring the device's dumps, the Δ gate and the report."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mlops_cv.config import Settings
from mlops_cv.config.settings import DataSettings
from mlops_cv.data import visdrone_vid
from mlops_cv.evaluation.track_scores import reading_key
from mlops_cv.optimize import edge_gate
from mlops_cv.optimize.edge_gate import (
    accuracy_gate,
    build_parser,
    device_report,
    on_screen,
    shown_readings,
    tracking_readings,
    tracking_report,
)
from mlops_cv.tracking import edge_record
from mlops_cv.tracking.metric_keys import (
    DETECTOR_RATE,
    FRAME_TO_TRACKS_RATE,
    PRIMARY,
    arrival_gap_key,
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

VARIANT = "ncnn-fp16-640"
TAGS = {"optimize.ncnn_fp16_640": f"runs:/abc/ncnn/{VARIANT}_ncnn_model"}
DESKTOP = metric_key(variant_prefix(VARIANT), PRIMARY)
DEVICE = metric_key(variant_device_prefix(VARIANT, "pi5"), PRIMARY)


def test_parser_defaults() -> None:
    args = build_parser(Settings()).parse_args([])
    assert (args.model_version, args.device_label) == (None, "pi5")


def test_gate_measures_the_gap_in_points() -> None:
    delta, within = accuracy_gate(0.2213, 0.2218, 0.5)
    assert delta == pytest.approx(-0.05)
    assert within


@pytest.mark.parametrize("device", [0.2160, 0.2280])
def test_gate_fails_either_way_past_the_tolerance(device: float) -> None:
    _, within = accuracy_gate(device, 0.2218, 0.5)
    assert not within


@pytest.fixture
def run_files(monkeypatch) -> dict[str, object]:
    """Record-run artifact path -> what ``load_dict`` / ``load_text`` read back from it."""
    files: dict[str, object] = {}
    monkeypatch.setattr(
        "mlflow.artifacts.load_dict",
        lambda uri: files.get(uri.removeprefix("runs:/abc/"), {"a.jpg": []}),
    )
    monkeypatch.setattr(
        "mlflow.artifacts.load_text", lambda uri: files[uri.removeprefix("runs:/abc/")]
    )
    return files


@pytest.fixture
def gate(tmp_path, monkeypatch, fake_mlflow, run_files):
    """``edge_gate.main`` over a subset and raw split in ``tmp_path`` and a record run ``abc``."""
    settings = Settings(data=DataSettings(subset_dir=tmp_path, raw_dir=tmp_path / "raw"))
    (tmp_path / "images" / "test").mkdir(parents=True)
    visdrone_vid.sequences_dir(tmp_path / "raw", "test").mkdir(parents=True)
    monkeypatch.setattr(edge_gate, "get_settings", lambda: settings)
    monkeypatch.setattr(edge_gate.client, "connect", lambda settings, experiment: fake_mlflow)
    monkeypatch.setattr(edge_gate.client, "registry", lambda settings: fake_mlflow.registry)
    monkeypatch.setattr(
        edge_gate.champion,
        "resolve",
        lambda s, v, target: SimpleNamespace(version="1", tags=TAGS) if target == "edge" else None,
    )

    def run(device_map: float, desktop: dict[str, float], dumped: bool = True) -> int:
        fake_mlflow.registry.add_run("abc", {"optimize.pi5.ncnn": "1.0"}, desktop)
        if dumped:
            fake_mlflow.registry.artifacts.add(("abc", edge_record.detections_path("pi5", VARIANT)))
        box = SimpleNamespace(mp=0.5, mr=0.4, map50=0.45, map=device_map)
        monkeypatch.setattr(
            "mlops_cv.evaluation.score_detections.score",
            lambda dets, yaml, split: SimpleNamespace(box=box),
        )
        return edge_gate.main([])

    return run


def test_a_pass_logs_the_device_readings_and_sets_measured(gate, fake_mlflow) -> None:
    assert gate(0.2207, {DESKTOP: 0.2218}) == 0
    assert fake_mlflow.metrics[DEVICE] == 0.2207
    delta = metric_key(variant_device_prefix(VARIANT, "pi5"), f"delta_{PRIMARY}_pt")
    assert fake_mlflow.metrics[delta] == pytest.approx(-0.11)
    assert fake_mlflow.tags == {edge_record.measured_tag("pi5"): "true"}
    assert "| ncnn | 1.0 |" in fake_mlflow.texts[edge_record.report_path("pi5")]


def test_a_gap_past_the_tolerance_exits_1_without_measured(gate, fake_mlflow) -> None:
    assert gate(0.2100, {DESKTOP: 0.2218}) == 1
    assert fake_mlflow.tags == {}
    assert "| fail |" in fake_mlflow.texts[edge_record.report_path("pi5")]


def test_a_missing_desktop_reading_names_make_optimize(gate, caplog) -> None:
    with caplog.at_level("ERROR"):
        assert gate(0.2207, {}) == 2
    assert "make optimize" in caplog.text


def test_a_missing_dump_names_the_device_bench(gate, caplog) -> None:
    with caplog.at_level("ERROR"):
        assert gate(0.2207, {DESKTOP: 0.2218}, dumped=False) == 2
    assert "python -m mlops_cv.edge.bench" in caplog.text


def test_a_missing_subset_names_make_ingest(gate, tmp_path, caplog) -> None:
    (tmp_path / "images" / "test").rmdir()
    with caplog.at_level("ERROR"):
        assert gate(0.2207, {DESKTOP: 0.2218}) == 2
    assert "make ingest" in caplog.text


def test_device_report_rows_carry_both_readings_latency_and_verdict() -> None:
    def desktop(v: str) -> str:
        return metric_key(variant_prefix(v), PRIMARY)

    def device(v: str) -> str:
        return metric_key(variant_device_prefix(v, "pi5"), PRIMARY)

    def latency(v: str, p: int) -> str:
        return metric_key(variant_device_latency_prefix(v, "pi5"), f"p{p}_ms")

    metrics = {
        desktop("ncnn-fp16-640"): 0.2218,
        device("ncnn-fp16-640"): 0.2213,
        latency("ncnn-fp16-640", 50): 171.42,
        latency("ncnn-fp16-640", 95): 180.07,
        desktop("ncnn-fp16-320"): 0.1500,
        device("ncnn-fp16-320"): 0.1400,
    }
    md = device_report(
        "models:/m/2",
        "pi5",
        ["ncnn-fp16-640", "ncnn-fp16-320"],
        metrics,
        0.5,
        {"ncnn": "1.0.2", "numpy": "2.4.6"},
    )
    assert md == (
        "# Edge report: pi5\n"
        "\n"
        "Model: `models:/m/2`\n"
        "\n"
        "| Variant | Desktop mAP50-95 | Device mAP50-95 | Δ pt | P50 ms | P95 ms | Gate ±0.5 pt |\n"
        "|---|---|---|---|---|---|---|\n"
        "| `ncnn-fp16-640` | 0.2218 | 0.2213 | -0.05 | 171.42 | 180.07 | pass |\n"
        "| `ncnn-fp16-320` | 0.1500 | 0.1400 | -1.00 | — | — | fail |\n"
        "\n"
        "| Package | Version |\n"
        "|---|---|\n"
        "| ncnn | 1.0.2 |\n"
        "| numpy | 2.4.6 |\n"
    )


# --- tracking readings: recorded beside the gate, never gating -------------------------------

PERSON, CAR = 1, 4  # raw VisDrone categories: merged person (0) and vehicle (1)
TORCH = "torch-fp32-640"  # a measured baseline: tracks, no detections dump
REPLAY_SCALE = (12.8, 7.2)  # a 100x100 source into the 1280x720 replay frame


def _clip(frames: int = 4) -> list[visdrone_vid.Image]:
    """A person and a car moving through a 100x100 sequence, one id each."""
    return [
        visdrone_vid.Image(
            f"s_{f}.jpg",
            Path(f"s_{f}.jpg"),
            100,
            100,
            np.array([[f, 0, 10, 10], [50, 50 + f, 10, 10]], float),
            np.array([PERSON, CAR]),
            np.array([1, 2]),
            np.zeros((0, 4)),
            "s",
            f + 1,
        )
        for f in range(frames)
    ]


def _drawn(
    images: list[visdrone_vid.Image], from_frame: int = 0, scale: tuple[float, float] = (1, 1)
) -> dict[str, np.ndarray]:
    """Tracks on the ground truth's boxes from ``from_frame`` on, ids from 0 as the tracker's."""
    sx, sy = scale
    out = {}
    for i, im in enumerate(images):
        xyxy = np.column_stack([im.boxes[:, :2], im.boxes[:, :2] + im.boxes[:, 2:]])
        rows = np.column_stack([xyxy * [sx, sy, sx, sy], [0.9, 0.8], [0, 1], [0, 1]])
        out[im.name] = rows if i >= from_frame else np.zeros((0, 7))
    return out


def test_tracks_on_the_ground_truth_score_perfectly_and_time_to_track_adds_the_latency() -> None:
    pytest.importorskip("trackeval")
    images = _clip()
    out = tracking_readings(images, _drawn(images), "p", latency_s=0.07)
    for field in ("HOTA", "IDF1", "AssA", "DetA"):
        assert out[reading_key("p", field)] == pytest.approx(1.0), field
    assert out[reading_key("p", "IDF1", "vehicle")] == pytest.approx(1.0)
    assert out[reading_key("p", "IDSW")] == 0
    assert out[time_to_track_key("p", "p95")] == pytest.approx(0.07)
    late = tracking_readings(images, _drawn(images, from_frame=2), "p", latency_s=0.07)
    assert late[reading_key("p", "HOTA")] < 1
    assert late[time_to_track_key("p", "p50")] == pytest.approx(2 / 30 + 0.07)
    assert late[time_to_track_matched_key("p")] == 1.0
    never = tracking_readings(images, _drawn(images, from_frame=4), "p")
    assert never[time_to_track_matched_key("p")] == 0.0
    assert time_to_track_key("p", "p50") not in never


def test_the_screen_holds_the_last_shown_frame_until_the_next() -> None:
    """Unshown frames keep what was on screen; before the first shown frame there was nothing."""
    images = _clip(5) + [replace(im, name=f"t_{im.frame}", sequence="t") for im in _clip(2)]
    a, b = np.full((1, 7), 1.0), np.full((2, 7), 2.0)
    held = on_screen(images, {"s_1.jpg": a, "s_3.jpg": b})
    assert list(held) == [f"s_{f}.jpg" for f in range(5)]  # an unshown sequence is not scored
    assert held["s_0.jpg"].shape == (0, 7)
    assert held["s_1.jpg"] is a and held["s_2.jpg"] is a
    assert held["s_3.jpg"] is b and held["s_4.jpg"] is b


def test_a_shown_record_yields_its_detector_rate_arrival_gap_and_time_per_level() -> None:
    def shown(t: float, drawn: str | None, drawn_t: float | None, level: int):
        return edge_record.ShownFrame(
            frame=f"{t}", arrival_s=t, drawn=drawn, drawn_arrival_s=drawn_t, level=level
        )

    frames = [
        shown(0.0, None, None, 0),
        shown(0.1, "a", 0.0, 0),
        shown(0.2, "a", 0.0, 1),
        shown(0.3, "c", 0.2, 1),
        shown(0.4, "c", 0.2, 2),
    ]
    out = shown_readings(frames, "p")
    assert out[metric_key("p", DETECTOR_RATE)] == pytest.approx(2 / 0.4)  # a, c in 0.4 s
    assert out[arrival_gap_key("p", "p95")] == pytest.approx(0.2)  # gaps 0.1 0.2 0.1 0.2
    # each frame is on screen until the next arrives; the last one's time is unknown
    assert out[level_time_key("p", 0)] == pytest.approx(0.2)
    assert out[level_time_key("p", 1)] == pytest.approx(0.2)
    assert out[level_time_key("p", 2)] == 0


@pytest.fixture
def tracked(gate, monkeypatch, fake_mlflow, run_files):
    """``gate`` over ``_clip()`` as the test split, TrackEval stubbed to HOTA 0.5, IDF1 0.6."""
    monkeypatch.setattr(edge_gate.visdrone_vid, "read_split", lambda *a, **k: _clip())
    scored: dict[str, list[str]] = {}

    def readings(images, tracked, prefix):
        scored[prefix] = [im.name for im in images]
        return {reading_key(prefix, "HOTA"): 0.5, reading_key(prefix, "IDF1"): 0.6}

    monkeypatch.setattr(edge_gate.track_scores, "readings", readings)

    def add(path: str, content: object) -> None:
        fake_mlflow.registry.artifacts.add(("abc", path))
        run_files[path] = content

    def dump(variant: str, tracks: dict[str, np.ndarray]) -> None:
        add(edge_record.tracks_path("pi5", variant), edge_record.to_payload(tracks))
        stages = {"decode": 1000.0, "preprocess": 10.0, "inference": 50.0, "nms": 5.0}
        timings = {s: [ms] * 4 for s, ms in (stages | {"tracker": 5.0}).items()}
        add(
            edge_record.timings_path("pi5", variant),
            {"threads": 4, "stages_ms": timings, "thermal": []},
        )

    def record(name: str, drawn: dict[str, np.ndarray]) -> None:
        lines = [
            edge_record.ShownFrame(
                frame=f,
                arrival_s=i / 30,
                drawn=f,
                drawn_arrival_s=i / 30,
                tracks=rows.tolist(),
                level=0,
            )
            for i, (f, rows) in enumerate(drawn.items())
        ]
        add(edge_record.shown_path("pi5", name), "\n".join(x.model_dump_json() for x in lines))

    return SimpleNamespace(gate=gate, add=add, dump=dump, record=record, scored=scored)


def test_every_tracks_dump_and_replay_record_is_scored_and_reported(tracked, fake_mlflow) -> None:
    images = _clip()
    tracked.dump(VARIANT, _drawn(images, from_frame=1))
    tracked.dump(TORCH, _drawn(images, from_frame=1))
    drawn = _drawn(images, scale=REPLAY_SCALE)
    tracked.record("replay", {k: drawn[k] for k in ("s_0.jpg", "s_2.jpg")})  # 1 and 3 never shown
    tracked.record("camera", {"17": np.zeros((0, 7)), "18": np.zeros((0, 7))})
    rate = metric_key(variant_device_tracking_prefix(VARIANT, "pi5"), FRAME_TO_TRACKS_RATE)

    assert tracked.gate(0.2207, {DESKTOP: 0.2218, rate: 14.1348}) == 0

    metrics = fake_mlflow.metrics
    for variant in (VARIANT, TORCH):
        prefix = variant_device_tracking_prefix(variant, "pi5")
        assert metrics[reading_key(prefix, "HOTA")] == 0.5
        # one frame late, plus the pass's p95 over every stage but decode
        assert metrics[time_to_track_key(prefix, "p50")] == pytest.approx(1 / 30 + 0.070)
        assert metrics[time_to_track_matched_key(prefix)] == 1.0
    seen = shown_tracking_prefix("pi5", "replay")
    assert tracked.scored[seen] == [im.name for im in images]  # every frame, as held on screen
    assert metrics[time_to_track_key(seen, "p95")] == 0.0  # drawn in the replay frame
    assert metrics[time_to_track_matched_key(seen)] == 1.0
    assert metrics[metric_key(seen, DETECTOR_RATE)] == pytest.approx(60)  # 2 drawn in 1/30 s
    camera = shown_tracking_prefix("pi5", "camera")
    assert metrics[level_time_key(camera, 0)] == pytest.approx(1 / 30)
    assert reading_key(camera, "HOTA") not in metrics  # no ground truth
    report = fake_mlflow.texts[edge_record.tracking_report_path("pi5")]
    assert f"| `{TORCH}` | 0.5000 |" in report
    assert "| 14.13 |" in report
    assert "| shown `replay` | 0.5000 |" in report


@pytest.mark.parametrize(("device_map", "verdict"), [(0.2207, 0), (0.2100, 1)])
def test_tracking_readings_never_move_the_gate_verdict(
    tracked, fake_mlflow, device_map: float, verdict: int
) -> None:
    tracked.dump(VARIANT, {im.name: np.zeros((0, 7)) for im in _clip()})
    assert tracked.gate(device_map, {DESKTOP: 0.2218}) == verdict
    assert (edge_record.measured_tag("pi5") in fake_mlflow.tags) == (verdict == 0)
    prefix = variant_device_tracking_prefix(VARIANT, "pi5")
    assert fake_mlflow.metrics[time_to_track_matched_key(prefix)] == 0.0
    assert edge_record.tracking_report_path("pi5") in fake_mlflow.texts


@pytest.mark.parametrize(("device_map", "verdict"), [(0.2207, 0), (0.2100, 1)])
def test_a_bad_shown_record_is_logged_and_never_moves_the_verdict(
    tracked, fake_mlflow, caplog, device_map: float, verdict: int
) -> None:
    tracked.add(edge_record.shown_path("pi5", "broken"), '{"frame": "s_0.jpg"}')  # no stamp, level
    with caplog.at_level("ERROR"):
        assert tracked.gate(device_map, {DESKTOP: 0.2218}) == verdict
    assert (edge_record.measured_tag("pi5") in fake_mlflow.tags) == (verdict == 0)
    assert "tracking readings not recorded" in caplog.text


def test_a_tracks_dump_short_of_the_split_is_an_error_for_that_dump_only(
    tracked, fake_mlflow, caplog
) -> None:
    images = _clip()
    tracked.dump(VARIANT, {k: v for k, v in _drawn(images).items() if k != "s_3.jpg"})
    tracked.dump(TORCH, _drawn(images))
    with caplog.at_level("ERROR"):
        assert tracked.gate(0.2207, {DESKTOP: 0.2218}) == 0
    assert "covers 3 of 4" in caplog.text
    assert reading_key(variant_device_tracking_prefix(VARIANT, "pi5"), "HOTA") not in (
        fake_mlflow.metrics
    )
    assert reading_key(variant_device_tracking_prefix(TORCH, "pi5"), "HOTA") in fake_mlflow.metrics


def test_without_the_raw_split_tracking_is_skipped_with_a_warning(
    tracked, fake_mlflow, tmp_path, caplog
) -> None:
    tracked.dump(VARIANT, _drawn(_clip()))
    visdrone_vid.sequences_dir(tmp_path / "raw", "test").rmdir()
    with caplog.at_level("WARNING"):
        assert tracked.gate(0.2207, {DESKTOP: 0.2218}) == 0
    assert fake_mlflow.tags == {edge_record.measured_tag("pi5"): "true"}
    assert "tracking not scored" in caplog.text and "DATA__RAW_DIR" in caplog.text


def test_tracking_report_rows_carry_each_sources_readings() -> None:
    dumped = variant_device_tracking_prefix(VARIANT, "pi5")
    seen = shown_tracking_prefix("pi5", "replay")
    fields = {"HOTA": 0.3583, "DetA": 0.2655, "AssA": 0.4915, "IDF1": 0.4195, "IDSW": 1434.0}
    per_class = {
        ("person", "HOTA"): 0.2064,
        ("person", "IDF1"): 0.2266,
        ("vehicle", "HOTA"): 0.4901,
        ("vehicle", "IDF1"): 0.6134,
        ("two-three-wheeler", "HOTA"): 0.2214,
        ("two-three-wheeler", "IDF1"): 0.2510,
    }
    metrics = {reading_key(dumped, f): v for f, v in fields.items()}
    metrics |= {reading_key(dumped, f, c): v for (c, f), v in per_class.items()}
    metrics |= {
        metric_key(dumped, FRAME_TO_TRACKS_RATE): 14.1348,
        time_to_track_key(dumped, "p50"): 0.2732,
        time_to_track_key(dumped, "p95"): 5.7398,
        time_to_track_matched_key(dumped): 0.5761,
        reading_key(seen, "HOTA"): 0.30,
        metric_key(seen, DETECTOR_RATE): 9.87,
        arrival_gap_key(seen, "p95"): 0.1234,
        level_time_key(seen, 0): 280.5,
        level_time_key(seen, 2): 19.5,
    }
    md = tracking_report(
        "models:/m/3", "pi5", {f"`{VARIANT}`": dumped, "shown `replay`": seen}, metrics
    )
    assert md == (
        "# Tracking report: pi5\n"
        "\n"
        "Model: `models:/m/3`. Recorded, not gated.\n"
        "\n"
        "| Source | HOTA | DetA | AssA | IDF1 | IDSW | Frames→tracks /s "
        "| Time-to-track p50 s | p95 s | Objects tracked |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
        "| `ncnn-fp16-640` | 0.3583 | 0.2655 | 0.4915 | 0.4195 | 1434 | 14.13 "
        "| 0.27 | 5.74 | 57.6 % |\n"
        "| shown `replay` | 0.3000 | — | — | — | — | — | — | — | — |\n"
        "\n"
        "| Source | person HOTA | person IDF1 | vehicle HOTA | vehicle IDF1 "
        "| two-three-wheeler HOTA | two-three-wheeler IDF1 |\n"
        "|---|---|---|---|---|---|---|\n"
        "| `ncnn-fp16-640` | 0.2064 | 0.2266 | 0.4901 | 0.6134 | 0.2214 | 0.2510 |\n"
        "| shown `replay` | — | — | — | — | — | — |\n"
        "\n"
        "| Shown record | Detector /s | Arrival gap p95 s | L0 s | L1 s | L2 s | L3 s |\n"
        "|---|---|---|---|---|---|---|\n"
        "| shown `replay` | 9.87 | 0.123 | 280.5 | — | 19.5 | — |\n"
    )
