"""Edge-tracking session driver: the plateau rule, pass order and reruns, session files, the log."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mlops_cv.edge import bench as edge_bench
from mlops_cv.tuning.edge_tracking import session
from mlops_cv.tuning.edge_tracking.session import Pass, Plateau, SessionConfig

CONFIGS = Path(__file__).parents[2] / "configs" / "tuning" / "edge-tracking"
NOW = 10_000.0


def ramp(start_c: float, end_c: float, seconds: int = 300) -> list[tuple[float, float]]:
    """1 Hz samples rising linearly from ``start_c`` to ``end_c`` over the window up to NOW."""
    return [
        (NOW - seconds + i, start_c + (end_c - start_c) * i / (seconds - 1)) for i in range(seconds)
    ]


def test_plateau_holds_under_one_degree_over_the_window() -> None:
    check = session.plateau(ramp(80.0, 80.6), NOW, 300, 1.0)
    assert check.ok
    assert check.start_c == pytest.approx(80.009, abs=0.001)  # mean of the first 10 s
    assert check.end_c == pytest.approx(80.591, abs=0.001)


def test_plateau_fails_on_a_one_degree_rise_or_a_short_log() -> None:
    assert not session.plateau(ramp(80.0, 81.2), NOW, 300, 1.0).ok
    assert not session.plateau(ramp(80.0, 80.0, seconds=200), NOW, 300, 1.0).ok


def test_one_noisy_sample_neither_passes_nor_fails_the_window() -> None:
    samples = ramp(80.0, 80.0)
    samples[-1] = (NOW, 83.0)  # one spike at the end: 10-s mean moves 0.3 C
    assert session.plateau(samples, NOW, 300, 1.0).ok


def test_passes_run_in_order_and_failed_plateaus_rerun_once_at_the_end() -> None:
    passes = [Pass(name=n, argv=["edge.bench"]) for n in ("a", "b", "c")]
    plateaus = iter([True, False, True, False])  # b fails, and fails again on its rerun
    ran = []
    saved = []

    records = session.run_passes(
        passes,
        check=lambda: Plateau(start_c=80, end_c=80, samples=300, ok=next(plateaus)),
        run=lambda p: ran.append(p.name) or 0,
        saved=lambda rs: saved.append(len(rs)),
    )

    assert ran == ["a", "b", "c", "b"]
    assert [(r.name, r.rerun, r.plateau.ok) for r in records] == [
        ("a", False, True),
        ("b", False, False),
        ("c", False, True),
        ("b", True, False),
    ]
    assert saved == [1, 2, 3, 4]  # the record is written after every pass


def test_a_pass_that_exits_non_zero_reruns_once_at_the_end() -> None:
    passes = [Pass(name=n, argv=["edge.bench"]) for n in ("a", "b")]
    codes = iter([1, 0, 1])
    ran = []
    records = session.run_passes(
        passes,
        check=lambda: Plateau(start_c=80, end_c=80, samples=300, ok=True),
        run=lambda p: ran.append(p.name) or next(codes),
        saved=lambda rs: None,
    )
    assert ran == ["a", "b", "a"]
    assert [(r.name, r.rerun, r.exit_code) for r in records][-1] == ("a", True, 1)


class Heater:
    def __init__(self) -> None:
        self.stopped = False

    def terminate(self) -> None:
        self.stopped = True

    def wait(self) -> int:
        return 0


def settle(oks: list[bool], max_s: float = 60) -> tuple[Plateau, list[Heater]]:
    """``session.settle`` over plateau checks that come out as ``oks``, recording heaters."""
    checks, heaters = iter(oks), []
    checked = session.settle(
        check=lambda: Plateau(start_c=70, end_c=70, samples=300, ok=next(checks)),
        heat=lambda: heaters.append(Heater()) or heaters[-1],
        poll_s=0,
        max_s=max_s,
    )
    return checked, heaters


def test_settle_starts_no_heater_on_a_plateau() -> None:
    checked, heaters = settle([True])
    assert checked.ok and not heaters


def test_settle_heats_until_the_plateau_holds_then_stops_the_heater() -> None:
    checked, heaters = settle([False, False, True])
    assert checked.ok and len(heaters) == 1 and heaters[0].stopped


def test_settle_gives_up_after_max_s_with_the_failed_check() -> None:
    checked, heaters = settle([False] * 3, max_s=0)
    assert not checked.ok and heaters[0].stopped


def test_pass_argv_runs_a_package_module_and_fills_in_the_session_dir() -> None:
    p = Pass(name="noise", argv=["tuning.edge_tracking.bench", "--out", "{out}/noise-1"])
    assert session.pass_argv(p, Path("/data/s"))[1:] == [
        "-m",
        "mlops_cv.tuning.edge_tracking.bench",
        "--out",
        "/data/s/noise-1",
    ]


@pytest.mark.parametrize("name", ["session-a.yaml", "session-b.yaml"])
def test_session_files_load_and_name_existing_modules(name: str) -> None:
    config = SessionConfig.load(CONFIGS / name)
    assert config.warmup.minutes == 20 and config.plateau_s == 300 and config.plateau_c == 1.0
    for p in config.passes:
        assert importlib.util.find_spec(f"mlops_cv.{p.argv[0]}"), p.name


def test_thermal_log_writes_a_line_a_second(tmp_path: Path, monkeypatch) -> None:
    temp, clock = tmp_path / "temp", tmp_path / "clock"
    temp.write_text("61250\n")
    clock.write_text("2400000\n")
    monkeypatch.setattr(edge_bench, "TEMP", temp)
    monkeypatch.setattr(edge_bench, "ARM_CLOCK", clock)
    with session.ThermalLog(tmp_path / "thermal.csv") as log:
        time.sleep(1.5)
    lines = (tmp_path / "thermal.csv").read_text().splitlines()
    assert lines[0] == "t,mono,temp_c,arm_mhz"
    assert len(lines) == 3 and lines[1].endswith(",61.25,2400.0")
    assert [c for _, c in log.samples] == [61.25, 61.25]


def test_thermal_log_survives_an_unreadable_sensor(tmp_path: Path, monkeypatch) -> None:
    temp, clock = tmp_path / "temp", tmp_path / "clock"
    clock.write_text("2400000\n")
    monkeypatch.setattr(edge_bench, "TEMP", temp)  # not there yet: the first read fails
    monkeypatch.setattr(edge_bench, "ARM_CLOCK", clock)
    with session.ThermalLog(tmp_path / "thermal.csv") as log:
        time.sleep(0.5)
        temp.write_text("61250\n")
        time.sleep(1.0)
    assert [c for _, c in log.samples] == [61.25]


def test_the_driver_never_imports_torch_or_the_detectors() -> None:
    code = (
        "import sys, mlops_cv.tuning.edge_tracking.session; "
        "print(sorted({'torch', 'ultralytics', 'mlops_cv.tuning.edge_tracking.detectors'} "
        "& sys.modules.keys()))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


@pytest.fixture
def driver(tmp_path: Path, monkeypatch) -> list[list[str]]:
    """``session.main`` with sysfs faked and every subprocess recorded; the second pass fails."""
    temp, clock = tmp_path / "temp", tmp_path / "clock"
    temp.write_text("61250\n")
    clock.write_text("2400000\n")
    monkeypatch.setattr(edge_bench, "TEMP", temp)
    monkeypatch.setattr(edge_bench, "ARM_CLOCK", clock)
    # idle_s: the thermal log's first sample lands before the first plateau check
    (tmp_path / "s.yaml").write_text(
        "idle_s: 0.2\nwarmup: {detector: torch, model_version: '5', minutes: 0}\nplateau_s: 1\n"
        "passes:\n  - {name: a, argv: [edge.bench]}\n  - {name: b, argv: [edge.bench, '{out}']}\n"
    )
    calls: list[list[str]] = []

    def run(argv: list[str]) -> int:
        calls.append(argv)
        if argv[2].endswith(".warmup"):
            Path(argv[-1]).write_text(json.dumps({"variant": "torch-fp32-640", "forwards": 3}))
        return int(argv[-1].endswith("out"))

    monkeypatch.setattr(session, "run_module", run)
    return calls


def test_main_warms_up_in_a_subprocess_then_runs_and_reruns_passes(tmp_path, driver) -> None:
    out = tmp_path / "out"
    assert session.main([str(tmp_path / "s.yaml"), "--out", str(out)]) == 0
    assert [argv[2] for argv in driver] == ["mlops_cv.tuning.edge_tracking.warmup"] + [
        "mlops_cv.edge.bench"
    ] * 3
    assert driver[0][3:] == [
        *("--detector", "torch", "--model-version", "5"),
        *("--minutes", "0.0", "--out", str(out / "warmup.json")),
    ]
    record = json.loads((out / "session.json").read_text())
    assert record["warmup"]["forwards"] == 3
    assert [(p["name"], p["rerun"], p["exit_code"]) for p in record["passes"]] == [
        ("a", False, 0),
        ("b", False, 1),
        ("b", True, 1),
    ]


def test_main_refuses_an_out_that_holds_a_session(tmp_path, driver, caplog) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "session.json").write_text("{}")
    assert session.main([str(tmp_path / "s.yaml"), "--out", str(out)]) == 2
    assert "new --out" in caplog.text and not driver


def test_warm_up_reports_forward_times() -> None:
    from mlops_cv.tuning.edge_tracking.warmup import warm_up

    class Sleeper:
        imgsz = 32

        def forward(self, tensor: object) -> None:
            time.sleep(0.01)

    stats = warm_up(Sleeper(), None, 0.1)  # type: ignore[arg-type]
    assert 5 <= stats["forwards"] <= 10 and 10 <= stats["p50_ms"] < 20
