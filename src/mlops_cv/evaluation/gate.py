"""The promotion gate: absolute metric floors **plus** champion/challenger vs the registry
champion."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mlops_cv.tracking.metric_keys import PRIMARY, metric_key

if TYPE_CHECKING:
    from mlops_cv.config import Settings
    from mlops_cv.config.settings import ModelLine

logger = logging.getLogger(__name__)

GATE_PASSED_TAG = "gate.passed"


@dataclass(frozen=True)
class GateThresholds:
    """Absolute metric floors (default ``0.0``) + the challenger margin (default ``0.01``)."""

    min_map50_95: float = 0.0
    min_map50: float = 0.0
    min_precision: float = 0.0
    min_recall: float = 0.0
    min_improvement: float = 0.01  # challenger must beat the champion's primary by >= this


@dataclass(frozen=True)
class GateCheck:
    """One named pass/fail check, retained for the report table."""

    name: str
    value: float
    threshold: float
    passed: bool


@dataclass(frozen=True)
class GateResult:
    """The gate decision: ``passed`` is all absolute floors **and** the challenger comparison."""

    passed: bool
    checks: list[GateCheck]
    is_challenger_win: bool
    primary: str
    candidate_primary: float
    champion_primary: float | None

    def summary(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        if self.champion_primary is None:
            comp = f"{self.primary}={self.candidate_primary:.4f} (no champion — bootstrap win)"
        else:
            comp = (
                f"{self.primary}={self.candidate_primary:.4f} "
                f"vs champion {self.champion_primary:.4f}"
            )
        failed = [c.name for c in self.checks if not c.passed]
        tail = "" if self.passed else f"; failed: {', '.join(failed)}"
        return f"GATE {verdict}: {comp}{tail}"


def evaluate_gate(
    metrics: Mapping[str, float],
    thresholds: GateThresholds,
    champion_metrics: Mapping[str, float] | None,
    *,
    prefix: str = "test",
) -> GateResult:
    """Decide pass/fail from already-computed metric dicts.

    Two parts:
    (1) absolute floors — each ``min_*`` against ``metrics[f"{prefix}/<name>"]`` (``>=``,
    boundary inclusive);
    (2) champion/challenger — on the primary key (``prefix`` + :data:`PRIMARY`) — if
    ``champion_metrics`` is ``None`` or lacks it this is a bootstrap win, else the candidate wins
    when its primary ``>=`` the champion's plus ``min_improvement``. ``passed`` is all floors
    **and** the win.
    """
    primary = metric_key(prefix, PRIMARY)
    floor_specs: Sequence[tuple[str, str, float]] = (
        (PRIMARY, primary, thresholds.min_map50_95),
        ("mAP50", metric_key(prefix, "mAP50"), thresholds.min_map50),
        ("precision", metric_key(prefix, "precision"), thresholds.min_precision),
        ("recall", metric_key(prefix, "recall"), thresholds.min_recall),
    )
    checks = [
        GateCheck(name, float(metrics.get(key, 0.0)), thr, float(metrics.get(key, 0.0)) >= thr)
        for name, key, thr in floor_specs
    ]
    floors_pass = all(c.passed for c in checks)

    candidate_primary = float(metrics.get(primary, 0.0))
    champion_primary = (
        float(champion_metrics[primary])
        if champion_metrics is not None and primary in champion_metrics
        else None
    )
    if champion_primary is None:
        is_challenger_win = True
        challenger_threshold = 0.0
    else:
        challenger_threshold = champion_primary + thresholds.min_improvement
        is_challenger_win = candidate_primary >= challenger_threshold
    checks.append(
        GateCheck("challenger", candidate_primary, challenger_threshold, is_challenger_win)
    )

    return GateResult(
        passed=floors_pass and is_challenger_win,
        checks=checks,
        is_challenger_win=is_challenger_win,
        primary=primary,
        candidate_primary=candidate_primary,
        champion_primary=champion_primary,
    )


def fetch_champion_metrics(
    settings: Settings, target: str, line: ModelLine, *, registry: Any | None = None
) -> dict[str, float] | None:
    """``line``'s champion's training-run metrics, or ``None`` when the line has no champion yet.

    Only the challenger's own line: mAP cannot weigh one line's servability against another's.
    ``None`` means exactly "no champion yet" → :func:`evaluate_gate` treats the candidate as a
    bootstrap.
    """
    from mlops_cv.startup import StartupError
    from mlops_cv.tracking import champion

    try:
        version = champion.resolve(settings, target=target, line=line, registry=registry)
    except StartupError as exc:
        logger.info(f"no champion to compare against ({exc}) — bootstrap")
        return None
    return dict(champion.training_run(version, registry=registry).data.metrics)


def promote(
    settings: Settings, version: str | int, target: str, *, registry: Any | None = None
) -> None:
    """Point the champion alias of ``version``'s line at it; only a servable gate winner."""
    from mlops_cv.optimize.variants import served_tag
    from mlops_cv.orchestration.handoff import best_weights_uri
    from mlops_cv.startup import StartupError
    from mlops_cv.tracking import champion, client

    name = settings.mlflow.registered_model(target)
    reg = client.registry(settings, injected=registry)
    entity = reg.get_model_version(name, str(version))
    run = champion.training_run(entity, registry=reg)
    weights = f"MODEL={best_weights_uri(run.info.run_id)} RUN_ID={run.info.run_id} TARGET={target}"
    if run.data.tags.get(GATE_PASSED_TAG) != "True":
        raise StartupError(
            f"not promoting v{version}: its training run carries no passing gate verdict "
            f"({GATE_PASSED_TAG}={run.data.tags.get(GATE_PASSED_TAG)}). Run `make eval {weights}`."
        )
    line = champion.training_line(run.info.run_id, registry=reg)
    tag = served_tag(target, line.imgsz)
    if tag not in entity.tags:
        raise StartupError(
            f"not promoting {name} v{version}: it is not servable (missing {tag}). "
            f"Run `make optimize {weights}`."
        )
    reg.set_registered_model_alias(name, champion.alias(line), str(version))
    logger.info(f"promoted {name} v{version} -> alias {champion.alias(line)!r}")
