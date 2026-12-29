"""Typed settings. Order of precedence: command line, then YAML file, then these defaults."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml

from .errors import ConfigError


@dataclass(frozen=True)
class DetectConfig:
    model: str = "yolox-tiny"
    score_threshold: float = 0.4
    iou_threshold: float = 0.45
    max_detections: int = 100
    threads: int = 0
    classes: tuple[str, ...] = ()
    ignore: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _between("score_threshold", self.score_threshold, 0, 1)
        _between("iou_threshold", self.iou_threshold, 0, 1)
        _between("max_detections", self.max_detections, 1, 10_000)
        _between("threads", self.threads, 0, 256)


@dataclass(frozen=True)
class TrainConfig:
    train_images: str
    train_annotations: str
    val_images: str
    val_annotations: str
    output_dir: str = "runs/train"
    base_model: str = "yolox-nano"
    pretrained: bool = True
    input_size: int = 416
    epochs: int = 30
    batch_size: int = 8
    learning_rate: float = 0.00125
    warmup_epochs: int = 1
    weight_decay: float = 0.0005
    ema_decay: float = 0.998
    augment: bool = True
    evaluate_every: int = 1
    seed: int = 0
    threads: int = 0

    def __post_init__(self) -> None:
        if self.base_model not in ("yolox-nano", "yolox-tiny"):
            raise ConfigError("base_model must be yolox-nano or yolox-tiny")
        if self.input_size % 32:
            raise ConfigError("input_size must be a multiple of 32")
        _between("input_size", self.input_size, 64, 1280)
        _between("epochs", self.epochs, 1, 1000)
        _between("batch_size", self.batch_size, 1, 256)
        _between("learning_rate", self.learning_rate, 1e-8, 1)
        _between("warmup_epochs", self.warmup_epochs, 0, self.epochs)
        _between("weight_decay", self.weight_decay, 0, 1)
        _between("ema_decay", self.ema_decay, 0, 0.99999)
        _between("evaluate_every", self.evaluate_every, 1, 1000)
        _between("threads", self.threads, 0, 256)


def _between(name: str, value: float, low: float, high: float) -> None:
    if not low <= value <= high:  # also rejects NaN
        raise ConfigError(f"{name} must be between {low} and {high}, got {value}")


T = TypeVar("T", DetectConfig, TrainConfig)


def load(kind: type[T], path: Path | None = None, overrides: dict[str, Any] | None = None) -> T:
    """Build a config from an optional YAML file plus overrides. Unknown keys are errors."""
    values: dict[str, Any] = {}
    if path is not None:
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except OSError as error:
            raise ConfigError(f"could not read config file '{path.name}'") from error
        except (yaml.YAMLError, UnicodeDecodeError) as error:
            raise ConfigError(f"'{path.name}' is not valid YAML") from error
        if loaded is not None and not isinstance(loaded, dict):
            raise ConfigError(f"'{path.name}' must contain key: value pairs")
        values.update(loaded or {})
    values.update({k: v for k, v in (overrides or {}).items() if v is not None})

    fields = {f.name: f for f in dataclasses.fields(kind)}
    if unknown := sorted(map(str, values.keys() - fields.keys())):
        raise ConfigError(f"unknown setting(s): {', '.join(unknown)}")
    required = {n for n, f in fields.items() if f.default is dataclasses.MISSING}
    if missing := sorted(required - values.keys()):
        raise ConfigError(f"missing setting(s): {', '.join(missing)}")
    return kind(**{name: _coerce(name, str(fields[name].type), v) for name, v in values.items()})


def _coerce(name: str, wanted: str, value: Any) -> Any:
    """Check the YAML type. `true` is not a number, and "0.4" in quotes is not one either."""
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    if wanted == "bool" and isinstance(value, bool):
        return value
    if wanted == "int" and is_number and float(value).is_integer():
        return int(value)
    if wanted == "float" and is_number:
        return float(value)
    if wanted == "str" and isinstance(value, str) and value:
        return value
    is_list = isinstance(value, list | tuple) and all(isinstance(v, str) for v in value)
    if wanted.startswith("tuple") and is_list:
        return tuple(value)
    raise ConfigError(f"{name} has the wrong type (expected {wanted})")
