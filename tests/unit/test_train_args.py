"""Unit tests for the training CLI parser (no GPU, no mlflow; defaults flow from Settings)."""

from __future__ import annotations

import pytest

from mlops_cv.config import load_settings
from mlops_cv.training.train import build_parser, parse_args


def _settings():
    return load_settings(base_dir="/nonexistent")  # model defaults, no env files


def test_defaults_from_settings() -> None:
    s = _settings()
    args = parse_args(s, [])
    assert args.epochs == s.training.epochs
    assert args.batch == s.training.batch
    assert args.device == s.training.device
    assert args.amp is True


def test_flag_overrides() -> None:
    args = build_parser(_settings()).parse_args(["--epochs", "5", "--imgsz", "320", "--no-amp"])
    assert args.epochs == 5
    assert args.imgsz == 320
    assert args.amp is False


def test_batch_override() -> None:
    args = build_parser(_settings()).parse_args(["--batch", "8"])
    assert args.batch == 8


def test_trial_flags() -> None:
    args = build_parser(_settings()).parse_args(
        ["--model", "yolo26n", "--seed", "2", "--set", "scale=[0.5,3.0]", "--no-register"]
    )
    assert (args.model, args.seed, args.register) == ("yolo26n", 2, False)
    assert args.overrides == [("scale", [0.5, 3.0])]


def test_production_defaults_register_into_the_server_target() -> None:
    args = parse_args(_settings(), [])
    assert (args.target, args.register, args.overrides) == ("server", True, [])


@pytest.mark.parametrize(
    ("target", "line"), [("server", ("yolo26m", 1280)), ("edge", ("yolo26n", 640))]
)
def test_each_target_trains_its_served_line_by_default(target: str, line: tuple) -> None:
    args = parse_args(_settings(), ["--target", target])
    assert (args.model, args.imgsz) == line


def test_flags_train_another_line() -> None:
    args = parse_args(_settings(), ["--target", "edge", "--imgsz", "320"])
    assert (args.model, args.imgsz) == ("yolo26n", 320)


def test_set_needs_key_equals_value() -> None:
    with pytest.raises(SystemExit):
        build_parser(_settings()).parse_args(["--set", "scale"])
