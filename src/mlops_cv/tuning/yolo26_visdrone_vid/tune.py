"""Run one tuning stage: ``configs/tuning/<case>/<stage>.yaml`` -> one training process per trial.

Trials train one at a time, never register, and log to the tune experiment. Each trial's
latency is measured afterwards, alone on the GPU, onto its run.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mlops_cv.config import get_settings
from mlops_cv.data.subset import IMAGES_DIRNAME
from mlops_cv.optimize.variants import SERVER
from mlops_cv.orchestration.handoff import best_weights_uri
from mlops_cv.startup import exits_on_startup_error
from mlops_cv.training.train import TRIAL_SPLIT
from mlops_cv.tuning.common import load_stage
from mlops_cv.tuning.yolo26_visdrone_vid import EXPERIMENT

logger = logging.getLogger(__name__)

# Knobs with a named training flag (headed for Airflow); every other knob goes through ``--set``.
FLAGS = ("model", "imgsz", "epochs", "batch", "seed")
# A trial's dataset YAML (default: settings'), handed to training as ``DATA__DATASET_YAML``.
DATASET = "dataset"


def trial_argv(name: str, knobs: Mapping[str, Any]) -> list[str]:
    """The training command line for one trial; ``--set`` values travel as JSON (valid YAML)."""
    argv = [sys.executable, "-m", "mlops_cv.training", "--run-name", name, "--no-register"]
    for key, value in knobs.items():
        if key == DATASET:
            continue
        if key in FLAGS:
            argv += [f"--{key}", str(value)]
        else:
            argv += ["--set", f"{key}={json.dumps(value)}"]
    return argv


def trial_env(knobs: Mapping[str, Any]) -> dict[str, str]:
    """The training process's environment: the trial's ``dataset`` over the inherited one."""
    env = dict(os.environ)
    if DATASET in knobs:
        env["DATA__DATASET_YAML"] = str(knobs[DATASET])
    return env


def _record_latency(mlflow: Any, name: str, imgsz: int, since_ms: int) -> None:
    """Benchmark the trial's logged ``best.pt`` and log the latency onto its run."""
    from ultralytics import YOLO

    from mlops_cv.evaluation.evaluate import latency_stub
    from mlops_cv.tracking.resolve import resolve_model

    settings = get_settings()
    run = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string=f"attributes.run_name = '{name}' and attributes.start_time >= {since_ms}",
        order_by=["attributes.start_time DESC"],
        max_results=1,
        output_format="list",
    )[0]
    weights, _ = resolve_model(best_weights_uri(run.info.run_id))
    latency = latency_stub(
        YOLO(str(weights)),
        settings.data.subset_dir / IMAGES_DIRNAME / TRIAL_SPLIT,
        imgsz=imgsz,
        device=settings.training.device,
    )
    with mlflow.start_run(run_id=run.info.run_id):
        mlflow.log_metrics(latency)


@exits_on_startup_error
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run one tuning-grid stage, one process per trial.")
    p.add_argument("stage", type=Path, help="configs/tuning/<case>/<stage>.yaml")
    args = p.parse_args(argv)

    os.environ["MLFLOW__EXPERIMENT"] = EXPERIMENT  # trials inherit it: never production's
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(message)s")
    trials = load_stage(args.stage)

    since_ms = int(time.time() * 1000)
    failed = [
        name
        for name, knobs in trials.items()
        if subprocess.run(trial_argv(name, knobs), env=trial_env(knobs)).returncode
    ]

    from mlops_cv.tracking import client

    mlflow = client.connect(settings)
    for name, knobs in trials.items():
        if name not in failed:
            _record_latency(
                mlflow, name, knobs.get("imgsz", settings.served_line(SERVER).imgsz), since_ms
            )

    if failed:
        logger.error(f"{len(failed)}/{len(trials)} trials failed: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
