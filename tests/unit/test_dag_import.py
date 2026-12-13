"""DagBag import guard: every DAG under ``dags/`` parses cleanly with the expected topology.
Runs in CI (the ``airflow`` uv group is CI-synced).
"""

from __future__ import annotations

import os
import tempfile
from datetime import timedelta
from pathlib import Path

import pytest

# Importing airflow materializes AIRFLOW_HOME (default ~/airflow) as a side effect — point it at
# a throwaway BEFORE the importorskip below.
os.environ.setdefault("AIRFLOW_HOME", tempfile.mkdtemp(prefix="airflow-home-"))
os.environ.setdefault("AIRFLOW__CORE__LOAD_EXAMPLES", "False")

airflow = pytest.importorskip("airflow")

REPO = Path(__file__).resolve().parents[2]
DAGS_DIR = REPO / "dags"
CT_DAGS = {"server": "aerial_object_detection_ct_server", "edge": "aerial_object_detection_ct_edge"}
GPU_TASKS = {"train", "evaluate", "optimize"}
# One train -> evaluate -> gate -> optimize -> promote chain per configured model line.
CHAIN = {
    "train",
    "parse_train_output",
    "evaluate",
    "gate",
    "promote",
    "skip_promotion",
    "optimize",
}


@pytest.fixture(scope="module")
def dagbag():
    from airflow.dag_processing.dagbag import DagBag

    # The CT DAG requires these at parse time (no in-DAG fallbacks). Set them only while the DagBag
    # parses and revert on return, so they don't leak into other test modules' os.environ.
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HOST_SUBSET_DIR", str(REPO / "data" / "subset"))
        mp.setenv("HOST_WEIGHTS", str(REPO / "data" / "weights" / "yolo26s.pt"))
        mp.setenv("TRAIN_IMAGE", "mlops-cv-train:test")
        mp.setenv("BEAM_IMAGE", "mlops-cv-beam:test")
        mp.setenv("OPTIMIZE_IMAGE", "mlops-cv-optimize:test")
        mp.setenv("MLFLOW__TRACKING_URI", "http://mlflow:5000")
        mp.setenv("HOST_USER", "1234:5678")
        mp.setenv("HOST_USERNAME", "alice")
        return DagBag(dag_folder=str(DAGS_DIR), include_examples=False)


def test_dags_import_cleanly(dagbag) -> None:
    assert dagbag.import_errors == {}
    assert set(dagbag.dag_ids) == set(CT_DAGS.values())


@pytest.fixture(params=sorted(CT_DAGS))
def target(request) -> str:
    return request.param


@pytest.fixture
def ct(dagbag, target):
    return dagbag.dags[CT_DAGS[target]]  # the parsed in-memory DAG


@pytest.fixture
def lines(target):
    """Each configured line's task-group prefix and line: the DAG reads the same settings."""
    from mlops_cv.config import get_settings

    return {f"{line.model}-{line.imgsz}": line for line in get_settings().lines(target)}


def test_one_chain_per_configured_line(ct, target, lines) -> None:
    assert len(lines) == (2 if target == "edge" else 1)  # edge: served + fallback line
    shared = {"check_subset", "build_subset", "check_profiled", "profile", "validate_data"}
    assert {t.task_id for t in ct.tasks} == shared | {f"{g}.{c}" for g in lines for c in CHAIN}


def test_ct_dag_topology(ct, lines) -> None:
    down = {t.task_id: set(t.downstream_task_ids) for t in ct.tasks}
    assert down["check_subset"] == {"build_subset", "check_profiled"}  # self-heal branch
    assert down["build_subset"] == {"check_profiled"}
    assert down["check_profiled"] == {"profile", "validate_data"}  # skip-if-current branch
    assert down["profile"] == {"validate_data"}
    assert down["validate_data"] == {f"{g}.train" for g in lines}
    for g in lines:
        assert down[f"{g}.train"] == {f"{g}.parse_train_output"}
        # promote templates the version
        assert down[f"{g}.parse_train_output"] == {f"{g}.evaluate", f"{g}.promote"}
        assert down[f"{g}.evaluate"] == {f"{g}.gate"}
        # the champion/challenger branch
        assert down[f"{g}.gate"] == {f"{g}.optimize", f"{g}.skip_promotion"}
        assert down[f"{g}.optimize"] == {f"{g}.promote"}


def test_ct_dag_branch_joins_survive_skipped_paths(ct) -> None:
    rules = {t.task_id: t.trigger_rule for t in ct.tasks}  # str-enum: compares to its value
    assert rules["check_profiled"] == "none_failed_min_one_success"
    assert rules["validate_data"] == "none_failed_min_one_success"


def test_ct_dag_run_policy(ct) -> None:
    assert ct.catchup is False  # a missed week must not queue a backfill of GPU trainings
    assert ct.max_active_runs == 1  # one CT cycle at a time


def test_ct_dags_run_on_new_data_only(ct) -> None:
    assert type(ct.timetable).__name__ == "AssetTriggeredTimetable"  # weekly cron off for now
    assert "new-training-data" in str(ct.timetable.asset_condition)


def test_params_leave_the_line_to_the_serving_configuration(ct) -> None:
    """Which lines CT trains is a setting, never a trigger-form choice."""
    assert {name: ct.params[name] for name in ct.params} == {
        "head": "one-to-many",
        "epochs": 30,
        "batch": -1,
    }


def test_the_trigger_form_rejects_values_outside_the_enums(ct) -> None:
    from airflow.sdk.exceptions import ParamValidationError

    params = ct.params
    for name, bad in [("head", "nms"), ("epochs", 0)]:
        with pytest.raises(ParamValidationError):
            params.get_param(name).resolve(bad)


def test_each_chain_trains_and_gates_its_own_line(ct, target, lines) -> None:
    for g, line in lines.items():
        train = ct.get_task(f"{g}.train").command
        assert train[train.index("--target") + 1] == target
        assert (train[train.index("--model") + 1], train[train.index("--imgsz") + 1]) == (
            line.model,
            str(line.imgsz),
        )
        assert {"{{ params.epochs }}", "{{ params.batch }}"} <= set(train)
        for task_id in ("evaluate", "optimize"):
            cmd = ct.get_task(f"{g}.{task_id}").command
            assert cmd[cmd.index("--target") + 1] == target
            assert cmd[cmd.index("--head") + 1] == "{{ params.head }}"
            assert f"task_ids='{g}.parse_train_output'" in " ".join(cmd)  # its own run
            assert "--imgsz" not in cmd  # read from the training run


def test_gpu_tasks_share_the_pool_airflow_init_creates(ct, lines) -> None:
    """Two trainings at once spill label assignment onto the CPU (~10x slower)."""
    assert {t.task_id for t in ct.tasks if t.pool == "gpu"} == {
        f"{g}.{c}" for g in lines for c in GPU_TASKS
    }
    compose = (REPO / "docker-compose" / "docker-compose.airflow.yml").read_text(encoding="utf-8")
    assert "airflow pools set gpu 1 " in compose


def test_train_gets_the_long_timeout(ct, lines) -> None:
    for g in lines:
        assert {c: ct.get_task(f"{g}.{c}").execution_timeout for c in GPU_TASKS} == {
            "train": timedelta(hours=3),
            "evaluate": timedelta(hours=2),
            "optimize": timedelta(hours=2),
        }


def test_optimize_sits_between_the_gate_and_promotion(ct, lines) -> None:
    """Only a gate winner earns the GPU minutes; only a servable version becomes the champion."""
    for g in lines:
        assert ct.get_task(f"{g}.optimize").upstream_task_ids == {f"{g}.gate"}
        assert ct.get_task(f"{g}.promote").upstream_task_ids == {
            f"{g}.optimize",
            f"{g}.parse_train_output",
        }
        assert f"{g}.optimize" not in ct.get_task(f"{g}.skip_promotion").downstream_task_ids


def test_optimize_task_replies_with_nothing(ct, lines) -> None:
    """Data-prep precedent: no consumer reads a reply, so no reply contract is maintained."""
    assert all(ct.get_task(f"{g}.optimize").do_xcom_push is False for g in lines)


def test_optimize_task_needs_no_host_store(ct, lines) -> None:
    """Everything the optimize container produces is published to MLflow — an extra host mount
    would mean an artifact silently escaping the registry (and root-owned files on the host)."""
    for g in lines:
        assert ct.get_task(f"{g}.optimize").mounts == ct.get_task(f"{g}.train").mounts


def test_task_containers_run_as_the_host_user(ct) -> None:
    """Root in a task container writes root-owned files into the host's bind-mounted datasets."""
    from airflow.providers.docker.operators.docker import DockerOperator

    containers = [t for t in ct.tasks if isinstance(t, DockerOperator)]
    assert {t.task_id.rpartition(".")[2] for t in containers} == {
        "build_subset",
        "profile",
        "train",
        "evaluate",
        "optimize",
    }
    for task in containers:
        assert task.user == "1234:5678"
        assert task.environment["USER"] == "alice"  # MLflow's `mlflow.user` tag names the person
