"""The champion, resolved: alias -> model version -> the training run that produced it.

Each model line has its own champion alias, built here and nowhere else.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlops_cv.config import Settings
from mlops_cv.config.settings import ModelLine
from mlops_cv.startup import StartupError
from mlops_cv.tracking import client

if TYPE_CHECKING:
    from mlflow.entities import Run
    from mlflow.entities.model_registry import ModelVersion

# What fixes every "nothing has been promoted" state.
TRAIN_HINT = "Train and promote a model first (`make train`, then evaluation promotes a winner)."


def alias(line: ModelLine) -> str:
    """The registry alias marking ``line``'s champion: ``champion-<model>-<imgsz>``."""
    return f"champion-{line.model}-{line.imgsz}"


def served_line(settings: Settings, target: str) -> ModelLine:
    """The line ``target`` serves: the one its champion is resolved through."""
    from mlops_cv.training.train import TARGET_MODELS

    return ModelLine(TARGET_MODELS[target], settings.training.imgsz)


def uri(settings: Settings, target: str) -> str:
    """``target``'s served-line champion as a registry ref: ``models:/<model>@<alias>``."""
    return (
        f"models:/{settings.mlflow.registered_model(target)}@{alias(served_line(settings, target))}"
    )


def resolve(
    settings: Settings,
    version: str | None = None,
    *,
    target: str,
    line: ModelLine | None = None,
    registry: Any | None = None,
) -> ModelVersion:
    """``line``'s champion (default: the served line's) — or, given a number, that registered
    version — as the full entity.

    The entity, not its number: its tags carry the published-artifact addresses and its
    ``run_id`` names the training run. Raises :class:`StartupError` when the alias points at
    nothing (the ordinary state of a fresh install) or the pinned version does not exist.
    """
    from mlflow.exceptions import MlflowException

    name = settings.mlflow.registered_model(target)
    line_alias = alias(line or served_line(settings, target))
    reg = client.registry(settings, injected=registry)
    try:
        if version:
            return reg.get_model_version(name, version)
        return reg.get_model_version_by_alias(name, line_alias)
    except MlflowException as exc:
        hint = (
            f"'{name}' has no version {version} — check the number against the registry."
            if version
            else f"no '{line_alias}' alias on '{name}' — {TRAIN_HINT}"
        )
        raise StartupError(f"{hint} ({exc})") from exc


def training_run(version: ModelVersion, *, registry: Any | None = None) -> Run:
    """The run that produced ``version`` — where its metrics, tags and record runs live.

    Raises :class:`StartupError` when the version names no run (registered outside a tracked
    run) or the run it names is gone (pruned after promotion).
    """
    from mlflow.exceptions import MlflowException

    if not version.run_id:
        raise StartupError(
            f"model version {version.version} names no training run, so nothing records how it "
            f"was made. {TRAIN_HINT}"
        )
    try:
        return client.registry(injected=registry).get_run(version.run_id)
    except MlflowException as exc:
        raise StartupError(
            f"model version {version.version}'s training run {version.run_id} cannot be read "
            f"({exc}) — the run behind the promoted model is gone. {TRAIN_HINT}"
        ) from exc


def training_imgsz(run_id: str | None, *, registry: Any | None = None) -> int:
    """The imgsz a training run trained at: the model is evaluated, exported and served at it."""
    return int(_train_param(run_id, "imgsz", registry))


def training_line(run_id: str | None, *, registry: Any | None = None) -> ModelLine:
    """The model line a training run belongs to: its weights' size and its imgsz."""
    model = Path(_train_param(run_id, "model", registry)).stem
    return ModelLine(model, training_imgsz(run_id, registry=registry))


def _train_param(run_id: str | None, key: str, registry: Any | None) -> str:
    """One train arg of a training run: ultralytics' MLflow callback logs them as run params."""
    from mlflow.exceptions import MlflowException

    if not run_id:
        raise StartupError(f"no training run to read the model's {key} from. {TRAIN_HINT}")
    try:
        return client.registry(injected=registry).get_run(run_id).data.params[key]
    except (MlflowException, KeyError) as exc:
        raise StartupError(
            f"training run {run_id} records no {key} param ({exc!r}), so the model line it was "
            f"trained and is served at is unknown. {TRAIN_HINT}"
        ) from exc
