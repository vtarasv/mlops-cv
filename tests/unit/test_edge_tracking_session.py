"""Edge-tracking session driver: the plateau rule, pass order and reruns, session files, the log."""

from __future__ import annotations

import importlib.util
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
    assert lines[0] == "t,temp_c,arm_mhz"
    assert len(lines) == 3 and lines[1].endswith(",61.25,2400.0")
    assert [c for _, c in log.samples] == [61.25, 61.25]
