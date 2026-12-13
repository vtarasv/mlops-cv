"""A measurement session on the Pi: 1 Hz thermals, warm-up, passes that wait for a plateau."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Self

import numpy as np
import yaml
from pydantic import BaseModel

from mlops_cv.edge import bench as edge_bench
from mlops_cv.startup import StartupError, exits_on_startup_error

logger = logging.getLogger(__name__)

END_S = 10  # each end of the plateau window is a 10-s mean, so one noisy sample decides nothing
MIN_COVER = 0.9  # share of the window's 1 Hz samples a check needs
POLL_S = 10


class Warmup(BaseModel):
    detector: str  # one of the harness's detectors
    model_version: str
    minutes: float = 20


class Pass(BaseModel):
    name: str
    argv: list[str]  # a module under mlops_cv, then its arguments; {out} is the session dir


class SessionConfig(BaseModel):
    idle_s: float = 60
    warmup: Warmup
    plateau_s: float = 300
    plateau_c: float = 1.0
    settle_max_s: float = 900  # the longest a pass waits for its plateau
    passes: list[Pass]

    @classmethod
    def load(cls, path: Path) -> SessionConfig:
        return cls.model_validate(yaml.safe_load(path.read_text()))


class Plateau(BaseModel):
    start_c: float | None  # None: the log does not cover the window
    end_c: float | None
    samples: int
    ok: bool


class PassRecord(BaseModel):
    name: str
    rerun: bool
    start: float  # monotonic s, the thermal log's mono column
    end: float
    exit_code: int
    plateau: Plateau


def plateau(
    samples: list[tuple[float, float]], now: float, window_s: float, max_change_c: float
) -> Plateau:
    """The protocol's rule: temperature changed by less than ``max_change_c`` over the window."""
    temps = [c for t, c in samples if now - window_s <= t <= now]
    if len(temps) < MIN_COVER * window_s:
        return Plateau(start_c=None, end_c=None, samples=len(temps), ok=False)
    start, end = float(np.mean(temps[:END_S])), float(np.mean(temps[-END_S:]))
    return Plateau(start_c=start, end_c=end, samples=len(temps), ok=abs(end - start) < max_change_c)


def settle(
    check: Callable[[], Plateau],
    heat: Callable[[], subprocess.Popen],
    poll_s: float,
    max_s: float,
) -> Plateau:
    """Heat with the warm-up's load until the plateau rule holds, or ``max_s`` runs out."""
    if (checked := check()).ok:
        return checked
    heater, deadline = heat(), time.monotonic() + max_s
    try:
        while not (checked := check()).ok and time.monotonic() < deadline:
            time.sleep(poll_s)
    finally:
        heater.terminate()
        heater.wait()
    return checked


def run_passes(
    passes: list[Pass],
    check: Callable[[], Plateau],
    run: Callable[[Pass], int],
    saved: Callable[[list[PassRecord]], None],
) -> list[PassRecord]:
    """Every pass in order, then once more each that failed its plateau check or exited non-zero."""
    records: list[PassRecord] = []

    def one(p: Pass, rerun: bool) -> PassRecord:
        checked, start = check(), time.monotonic()
        logger.info(f"pass {p.name}{' (rerun)' if rerun else ''}: plateau {checked}")
        code = run(p)
        records.append(
            PassRecord(
                name=p.name,
                rerun=rerun,
                start=start,
                end=time.monotonic(),
                exit_code=code,
                plateau=checked,
            )
        )
        saved(records)
        return records[-1]

    failed = [p for p in passes if not (r := one(p, rerun=False)).plateau.ok or r.exit_code]
    for p in failed:
        one(p, rerun=True)
    return records


def warmup_argv(warmup: Warmup, minutes: float, out: Path) -> list[str]:
    return [sys.executable, "-m", "mlops_cv.tuning.edge_tracking.warmup"] + [
        *("--detector", warmup.detector, "--model-version", warmup.model_version),
        *("--minutes", str(minutes), "--out", str(out)),
    ]


def pass_argv(p: Pass, out: Path) -> list[str]:
    """The pass as a command in this interpreter (Session B's is the torch venv's)."""
    module, *args = (a.replace("{out}", str(out)) for a in p.argv)
    return [sys.executable, "-m", f"mlops_cv.{module}", *args]


class ThermalLog:
    """SoC temperature and ARM clock at 1 Hz to a CSV, flushed per line, until the block ends."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> Self:
        new = not self.path.exists()
        self._file = self.path.open("a", buffering=1)
        if new:
            self._file.write("t,mono,temp_c,arm_mhz\n")
        self._thread.start()
        return self

    def _run(self) -> None:
        due = time.monotonic()
        while True:
            try:
                temp_c = int(edge_bench.TEMP.read_text()) / 1000
                mhz = int(edge_bench.ARM_CLOCK.read_text()) / 1000
                mono = time.monotonic()
                self.samples.append((mono, temp_c))
                # wall time only here: the Pi has no RTC, and NTP steps the clock after boot
                self._file.write(f"{time.time():.3f},{mono:.3f},{temp_c},{mhz}\n")
            except OSError as exc:
                logger.warning(f"thermal sample skipped: {exc}")
            due += 1.0
            if self._stop.wait(max(0.0, due - time.monotonic())):
                return

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self._file.close()


def summary(samples: list[tuple[float, float]], start: float) -> dict[str, float]:
    temps = [c for t, c in samples if t >= start]
    if not temps:
        return {}
    return {"min_c": min(temps), "mean_c": float(np.mean(temps)), "max_c": max(temps)}


def run_module(argv: list[str]) -> int:
    """One pass or the warm-up, in a fresh interpreter: torch never loads in the driver."""
    return subprocess.run(argv).returncode


@exits_on_startup_error
def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "config", type=Path, nargs="?", help="session file (configs/tuning/edge-tracking)"
    )
    p.add_argument("--out", type=Path, required=True, help="thermal.csv and session.json go here")
    p.add_argument("--log-only", action="store_true", help="only the 1 Hz log, until stopped")
    args = p.parse_args(argv)
    if not args.log_only and args.config is None:
        p.error("a session file is needed unless --log-only")
    out: Path = args.out
    if not args.log_only and (out / "session.json").exists():
        raise StartupError(f"{out} already holds a session: give a new --out")
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # stopping by PID still closes the log

    with ThermalLog(out / "thermal.csv") as log:
        if args.log_only:
            threading.Event().wait()
        config = SessionConfig.load(args.config)
        record: dict[str, object] = {"config": config.model_dump()}

        def save(passes: list[PassRecord] | None = None) -> None:
            if passes is not None:
                record["passes"] = [r.model_dump() for r in passes]
            (out / "session.json").write_text(json.dumps(record, indent=1))

        start = time.monotonic()
        time.sleep(config.idle_s)
        record["idle"] = summary(log.samples, start)
        warmup, stats = config.warmup, out / "warmup.json"
        logger.info(f"warm-up: {warmup.detector} v{warmup.model_version} {warmup.minutes} min")
        start = time.monotonic()
        code = run_module(warmup_argv(warmup, warmup.minutes, stats))
        if code:
            raise StartupError(f"the warm-up exited {code}: see the log above")
        record["warmup"] = json.loads(stats.read_text()) | summary(log.samples, start)
        save()
        run_passes(
            config.passes,
            check=lambda: settle(
                check=lambda: plateau(
                    log.samples, time.monotonic(), config.plateau_s, config.plateau_c
                ),
                heat=lambda: subprocess.Popen(
                    warmup_argv(warmup, config.settle_max_s / 60 + 1, out / "heat.json")
                ),
                poll_s=POLL_S,
                max_s=config.settle_max_s,
            ),
            run=lambda ps: run_module(pass_argv(ps, out)),
            saved=save,
        )
    logger.info("session done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
