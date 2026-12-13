"""A measurement session on the Pi: 1 Hz thermals, warm-up, plateau-checked passes, reruns."""

from __future__ import annotations

import argparse
import json
import logging
import os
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

from mlops_cv.config import get_settings
from mlops_cv.data.visdrone_vid import split_sequences
from mlops_cv.edge import bench as edge_bench
from mlops_cv.edge.tracker import Detector
from mlops_cv.optimize.variants import EDGE
from mlops_cv.serving import prepost
from mlops_cv.startup import exits_on_startup_error
from mlops_cv.tracking import champion, client
from mlops_cv.tuning.edge_tracking import bench

logger = logging.getLogger(__name__)

END_S = 10  # each end of the plateau window is a 10-s mean, so one noisy sample decides nothing
MIN_COVER = 0.9  # share of the window's 1 Hz samples a check needs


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
    start: float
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


def run_passes(
    passes: list[Pass],
    check: Callable[[], Plateau],
    run: Callable[[Pass], int],
    saved: Callable[[list[PassRecord]], None],
) -> list[PassRecord]:
    """Every pass in order, then once more each whose plateau check failed."""
    records: list[PassRecord] = []

    def one(p: Pass, rerun: bool) -> PassRecord:
        checked, start = check(), time.time()
        logger.info(f"pass {p.name}{' (rerun)' if rerun else ''}: plateau {checked}")
        code = run(p)
        records.append(
            PassRecord(
                name=p.name,
                rerun=rerun,
                start=start,
                end=time.time(),
                exit_code=code,
                plateau=checked,
            )
        )
        saved(records)
        return records[-1]

    failed = [p for p in passes if not one(p, rerun=False).plateau.ok]
    for p in failed:
        one(p, rerun=True)
    return records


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
            self._file.write("t,temp_c,arm_mhz\n")
        self._thread.start()
        return self

    def _run(self) -> None:
        due = time.monotonic()
        while True:
            t = time.time()
            temp_c = int(edge_bench.TEMP.read_text()) / 1000
            mhz = int(edge_bench.ARM_CLOCK.read_text()) / 1000
            self.samples.append((t, temp_c))
            self._file.write(f"{t:.3f},{temp_c},{mhz}\n")
            due += 1.0
            if self._stop.wait(max(0.0, due - time.monotonic())):
                return

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self._file.close()


def warm_up(detector: Detector, tensor: np.ndarray, seconds: float) -> dict[str, float]:
    """Forward one frame for ``seconds``: forward p50 over all and over the last minute."""
    ms: list[tuple[float, float]] = []
    t0 = time.monotonic()
    while (now := time.monotonic()) - t0 < seconds:
        detector.forward(tensor)
        ms.append((now, 1000 * (time.monotonic() - now)))
    last = [m for t, m in ms if t > ms[-1][0] - 60]
    return {
        "forwards": len(ms),
        "p50_ms": float(np.median([m for _, m in ms])),
        "last_min_p50_ms": float(np.median(last)),
    }


def summary(samples: list[tuple[float, float]], start: float) -> dict[str, float]:
    temps = [c for t, c in samples if t >= start]
    return {"min_c": min(temps), "mean_c": float(np.mean(temps)), "max_c": max(temps)}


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
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)  # ultralytics' import sets OMP_NUM_THREADS=1, which would cap the passes
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # stopping by PID still closes the log

    with ThermalLog(args.out / "thermal.csv") as log:
        if args.log_only:
            threading.Event().wait()
        config = SessionConfig.load(args.config)
        record: dict[str, object] = {"config": config.model_dump()}

        def save(passes: list[PassRecord] | None = None) -> None:
            if passes is not None:
                record["passes"] = [r.model_dump() for r in passes]
            (args.out / "session.json").write_text(json.dumps(record, indent=1))

        start = time.time()
        time.sleep(config.idle_s)
        record["idle"] = summary(log.samples, start)
        settings = get_settings()
        client.connect(settings, experiment=False)
        version = champion.resolve(settings, config.warmup.model_version, target=EDGE)
        threads = edge_bench.build_parser(settings).get_default("threads")
        detector, variant = bench.load_detector(config.warmup.detector, version, threads)
        sequence = split_sequences(settings.data.raw_dir, edge_bench.SPLIT)[0]
        tensor = prepost.preprocess(prepost.load_image(min(sequence.glob("*.jpg"))), detector.imgsz)
        start = time.time()
        logger.info(f"warm-up: {variant} for {config.warmup.minutes} min")
        warmed = warm_up(detector, tensor, 60 * config.warmup.minutes)
        record["warmup"] = {"variant": variant, **warmed, **summary(log.samples, start)}
        del detector
        save()
        run_passes(
            config.passes,
            check=lambda: plateau(log.samples, time.time(), config.plateau_s, config.plateau_c),
            run=lambda ps: subprocess.run(pass_argv(ps, args.out), env=env).returncode,
            saved=save,
        )
    logger.info("session done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
