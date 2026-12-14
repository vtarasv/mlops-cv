"""Edge-tracking harness: the QR clock analysis and the CPU hog's pinning."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from mlops_cv.config import Settings
from mlops_cv.config.settings import DataSettings
from mlops_cv.data.visdrone_vid import sequences_dir
from mlops_cv.optimize.variants import artifact_tag
from mlops_cv.tracking import edge_record
from mlops_cv.tuning.edge_tracking import bench, qr_clock

LAYOUT = {"clock": [0, 0, 400, 400], "video": [400, 0, 880, 720]}


def qr(text: str, size: int) -> np.ndarray:
    """A black-on-white QR of ``text``, ``size`` px square with its quiet zone."""
    code = cv2.QRCodeEncoder.create().encode(text)
    code = cv2.copyMakeBorder(code, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    return cv2.resize(code, (size, size), interpolation=cv2.INTER_NEAREST)


def screenshot(clock: str, video: list[tuple[str, int, int, int]]) -> np.ndarray:
    """A 1280x720 page: the clock QR top left, and QRs placed at (x, y, size) in the video."""
    page = np.full((720, 1280), 255, np.uint8)
    page[:360, :360] = qr(clock, 360)
    for text, x, y, size in video:
        page[y : y + size, x : x + size] = qr(text, size)
    return cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)


def test_glass_to_glass_is_clock_minus_the_newest_qr_in_the_video(tmp_path: Path) -> None:
    (tmp_path / "layout.json").write_text(json.dumps(LAYOUT))
    shots = [
        screenshot("1797176717150", [("1797176717000", 500, 100, 300)]),
        # the camera also films the video itself: an older, smaller QR inside it
        screenshot(
            "1797176718000",
            [("1797176717770", 500, 100, 300), ("1797176717500", 900, 400, 200)],
        ),
        screenshot("1797176719000", []),  # nothing readable in the video
    ]
    for i, shot in enumerate(shots):
        cv2.imwrite(str(tmp_path / f"{i:05d}.jpg"), shot)

    result = qr_clock.analyse(tmp_path)

    assert result["glass_to_glass_ms"] == [150, 230]
    assert (result["screenshots"], result["clock_read"], result["video_read"]) == (3, 3, 2)
    assert result["read_rate"] == pytest.approx(2 / 3)
    assert result["repeat"]  # under 80 % readable


def write_capture(path: Path, pairs: list[tuple[int, int | None]]) -> None:
    """Screenshots with a clock QR and, unless None, one QR in the video, ms apart."""
    (path / "layout.json").write_text(json.dumps(LAYOUT))
    for i, (clock, video) in enumerate(pairs):
        shown = [] if video is None else [(str(video), 500, 100, 300)]
        cv2.imwrite(str(path / f"{i:05d}.jpg"), screenshot(str(clock), shown))


def test_readings_outside_the_window_are_dropped_and_counted(tmp_path: Path) -> None:
    t = 1797176717000
    write_capture(tmp_path, [(t, t - 100), (t, t + 40), (t, t - 5000), (t, t - 120)])
    result = qr_clock.analyse(tmp_path)
    assert result["glass_to_glass_ms"] == [100, 120]
    assert (result["video_read"], result["out_of_window"]) == (4, 2)
    assert result["read_rate"] == 0.5 and result["repeat"]


def test_half_the_hold_comes_off_each_reading_before_the_window(tmp_path: Path) -> None:
    t = 1797176717000
    write_capture(tmp_path, [(t, t - 150), (t, t - 200), (t, t - 10)])
    (tmp_path / "layout.json").write_text(json.dumps({**LAYOUT, "hold_ms": 50}))
    result = qr_clock.analyse(tmp_path)
    assert result["glass_to_glass_ms"] == [125, 175]  # 10 - 25 < 0: no latency to report
    assert result["out_of_window"] == 1


def test_the_page_holds_as_long_as_capture_asks_by_default() -> None:
    assert f"params.get('hold') ?? {qr_clock.HOLD_MS})" in qr_clock.PAGE.read_text()


def test_a_capture_at_80_percent_readable_stands(tmp_path: Path, caplog) -> None:
    t = 1797176717000
    write_capture(tmp_path, [(t, t - 100)] * 4 + [(t, None)])
    assert qr_clock.main(["analyse", str(tmp_path)]) == 0
    result = json.loads((tmp_path / "glass_to_glass.json").read_text())
    assert (result["read_rate"], result["repeat"]) == (0.8, False)


def test_analyse_without_a_capture_names_the_fix(tmp_path: Path, caplog) -> None:
    assert qr_clock.main(["analyse", str(tmp_path)]) == 2
    assert "qr_clock capture" in caplog.text


@pytest.mark.skipif((os.cpu_count() or 0) < 4, reason="needs cores 1-3")
def test_hog_spins_on_cores_1_to_3_only() -> None:
    hog = subprocess.Popen(
        [sys.executable, "-m", "mlops_cv.tuning.edge_tracking.hog", "--spinners", "1"]
    )
    children = Path(f"/proc/{hog.pid}/task/{hog.pid}/children")
    try:
        deadline = time.monotonic() + 20
        while not (spinners := children.read_text().split()) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert spinners, "no spinner started"
        assert os.sched_getaffinity(hog.pid) == {1, 2, 3}
        assert all(os.sched_getaffinity(int(pid)) == {1, 2, 3} for pid in spinners)
    finally:
        hog.terminate()
        hog.wait(10)
    time.sleep(0.5)
    assert not any(Path(f"/proc/{pid}").exists() for pid in spinners)  # stopping the hog stops all


FP16, FP32 = "runs:/abc/ncnn/ncnn-fp16-640_ncnn_model", "runs:/abc/ncnn/ncnn-fp32-640_ncnn_model"
VERSION = SimpleNamespace(
    version="3",
    run_id="train",
    source="runs:/train/weights/best.pt",
    tags={artifact_tag("ncnn-fp16-640"): FP16, artifact_tag("ncnn-fp32-640"): FP32},
)


def test_local_run_writes_what_mlflow_would_log(tmp_path: Path) -> None:
    run = bench.LocalRun(tmp_path)
    run.log_dict({"a": [1]}, "edge/pi5/x/tracks.json")
    run.log_metrics({"m": 1.5})
    assert json.loads((tmp_path / "edge/pi5/x/tracks.json").read_text()) == {"a": [1]}
    assert json.loads((tmp_path / "metrics.json").read_text()) == {"m": 1.5}


@pytest.mark.parametrize(
    ("name", "cls", "source", "variant"),
    [
        ("torch", "TorchDetector", "runs:/train/weights/best.pt", "torch-fp32-640"),
        ("ncnn-truefp32", "TrueFp32Detector", FP32, "ncnn-truefp32-640"),
        ("ncnn-served", "NcnnDetector", FP16, "ncnn-fp16-640"),
    ],
)
def test_load_detector_builds_each_detector_on_its_artifact(
    name: str, cls: str, source: str, variant: str, monkeypatch
) -> None:
    built = []
    monkeypatch.setattr(bench.champion, "training_imgsz", lambda run_id: 640)
    monkeypatch.setattr(bench, "download", lambda uri: Path(uri))
    for other in ("TorchDetector", "TrueFp32Detector", "NcnnDetector"):
        monkeypatch.setattr(bench, other, lambda *a, cls=other, **k: built.append((cls, a, k)))
    _, got = bench.load_detector(name, VERSION, 4)
    assert got == variant
    assert built == [(cls, (Path(source), 640), {"num_threads": 4})]


class BlankDetector:
    imgsz = 32

    def forward(self, tensor: np.ndarray) -> np.ndarray:
        return np.zeros((7, 1), np.float32)


@pytest.fixture
def harness(tmp_path: Path, monkeypatch, fake_mlflow) -> SimpleNamespace:
    """``bench.main`` over one test sequence, a fake registry and a recorded tracking pass."""
    (sequences_dir(tmp_path / "raw", "test") / "uav0000009_03358_v").mkdir(parents=True)
    settings = Settings(data=DataSettings(raw_dir=tmp_path / "raw"))
    fake_mlflow.registry.add_run("abc", {edge_record.measured_tag("pi5"): "true"})
    passes = []
    monkeypatch.setattr(bench, "get_settings", lambda: settings)
    monkeypatch.setattr(bench.client, "connect", lambda settings, experiment: fake_mlflow)
    monkeypatch.setattr(bench.champion, "resolve", lambda s, v, target: VERSION)
    monkeypatch.setattr(bench, "load_detector", lambda n, v, t: (BlankDetector(), "x-fp32-32"))
    monkeypatch.setattr(bench.edge_bench, "record_tracking_pass", lambda *a: passes.append(a))
    return SimpleNamespace(mlflow=fake_mlflow, passes=passes, out=tmp_path / "out")


def test_main_with_out_writes_packages_and_the_pass_locally(harness) -> None:
    args = ["--detector", "torch", "--sequences", "1", "--out", str(harness.out)]
    assert bench.main(args) == 0
    packages = json.loads((harness.out / edge_record.packages_path("pi5", "x-fp32-32")).read_text())
    assert (packages["numpy"], packages["cv2"]) == (np.__version__, cv2.__version__)
    (run, _, sequences, _, threads, variant, label) = harness.passes[0]
    assert isinstance(run, bench.LocalRun) and run.root == harness.out
    assert (len(sequences), threads, variant, label) == (1, 4, "x-fp32-32", "pi5")
    assert not harness.mlflow.dicts and not harness.mlflow.deleted  # the record run untouched


def test_main_on_the_record_run_logs_packages_and_ungates_it(harness) -> None:
    assert bench.main(["--detector", "torch"]) == 0
    packages = harness.mlflow.dicts[edge_record.packages_path("pi5", "x-fp32-32")]
    assert packages["numpy"] == np.__version__
    assert harness.mlflow.deleted == [edge_record.measured_tag("pi5")]
    assert harness.passes[0][0] is harness.mlflow


@pytest.mark.parametrize(
    "args", [["--detector", "torch", "--sequences", "1"], ["--detector", "ncnn-served"]]
)
def test_main_refuses_partial_or_served_readings_on_the_record_run(args, harness) -> None:
    with pytest.raises(SystemExit) as exc:
        bench.main(args)
    assert exc.value.code == 2
    assert not harness.passes


def test_hog_without_cores_1_to_3_names_the_fix(monkeypatch, caplog) -> None:
    from mlops_cv.tuning.edge_tracking import hog

    def refuse(pid: int, cores: set[int]) -> None:
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(hog.os, "sched_setaffinity", refuse)
    assert hog.main([]) == 2
    assert "Pi 5" in caplog.text


def test_compare_gives_zero_for_the_same_tracks_and_a_loss_for_dropped_ones(
    tmp_path: Path,
) -> None:
    pytest.importorskip("trackeval")
    from test_track_scores import _clip, _tracks_from_gt

    from mlops_cv.tuning.edge_tracking import compare

    images = _clip("a") + _clip("b")
    baseline = dict(zip([im.name for im in images], _tracks_from_gt(images), strict=True))
    path = tmp_path / "tracks.json"
    path.write_text(json.dumps(edge_record.to_payload(baseline)))
    same = compare.load_tracks(str(path))
    worse = {name: rows if name.startswith("a") else rows[:0] for name, rows in same.items()}

    assert compare.deltas(images, baseline, same, resamples=10) == {
        "HOTA": (0.0, 0.0, 0.0),
        "IDF1": (0.0, 0.0, 0.0),
    }
    # half the detections lost, association intact: HOTA sqrt(0.5 * 1), IDF1 2*8 / (16 + 8)
    result = compare.deltas(images, baseline, worse, resamples=10)
    assert result["HOTA"][0] == pytest.approx(0.5**0.5 - 1)
    assert result["IDF1"][0] == pytest.approx(2 / 3 - 1)
