"""The training loop: SGD, warm-up then cosine decay, weight averaging, best checkpoint by AP."""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import TrainConfig
from ..detector import Detector
from ..errors import InputError, ObjdetError
from ..evaluation import EVAL_IOU_THRESHOLD, EVAL_SCORE_THRESHOLD, evaluate
from ..models import CHECKPOINTS, fetch
from .dataset import CocoDetection, collate
from .export import export_onnx
from .network import build, load_pretrained, load_weights, save_weights

log = logging.getLogger(__name__)


class WeightAverage:
    """Exponential moving average of the weights. It usually scores better than the raw weights."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self._decay, self._updates = decay, 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self._updates += 1
        # Ramp up, so the average is not dominated by the starting weights.
        decay = self._decay * (1 - math.exp(-self._updates / 200))
        for average, current in zip(
            self.model.state_dict().values(), model.state_dict().values(), strict=True
        ):
            if average.dtype.is_floating_point:
                average.mul_(decay).add_(current, alpha=1 - decay)
            else:
                average.copy_(current)


def learning_rate_at(step: int, steps_per_epoch: int, config: TrainConfig) -> float:
    """Quadratic warm-up, then cosine decay to 5% of the peak."""
    warmup, total = config.warmup_epochs * steps_per_epoch, config.epochs * steps_per_epoch
    if step < warmup:
        return config.learning_rate * ((step + 1) / warmup) ** 2
    progress = (step - warmup) / max(1, total - warmup)
    return config.learning_rate * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))


def _optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.SGD:
    """Weight decay applies to weights only, not to biases or batch-norm scales."""
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    return torch.optim.SGD(
        [{"params": decay, "weight_decay": config.weight_decay}, {"params": no_decay}],
        lr=config.learning_rate,
        momentum=0.9,
        nesterov=True,
    )


def score_model(onnx_path: Path, annotations: Path, images: Path, threads: int) -> dict[str, Any]:
    """Score an exported model exactly as `objdet evaluate` does."""
    detector = Detector(
        onnx_path,
        score_threshold=EVAL_SCORE_THRESHOLD,
        iou_threshold=EVAL_IOU_THRESHOLD,
        threads=threads,
    )
    return evaluate(detector.detect, detector.class_names, annotations, images)


def train(config: TrainConfig) -> dict[str, Any]:
    """Train, keep the best epoch by validation AP, export it, and return a summary."""
    out = Path(config.output_dir)
    if (out / "summary.json").exists():
        raise InputError(f"'{out.name}' already holds a finished run; choose another output_dir")
    torch.manual_seed(config.seed)
    if config.threads:
        torch.set_num_threads(config.threads)

    val_images, val_annotations = Path(config.val_images), Path(config.val_annotations)
    dataset = CocoDetection(
        Path(config.train_images),
        Path(config.train_annotations),
        config.input_size,
        augment=config.augment,
    )
    names = dataset.class_names
    CocoDetection(val_images, val_annotations, config.input_size, class_names=names)  # fail early
    # A final batch of one image would break batch normalisation, so incomplete batches are dropped.
    loader = DataLoader(
        dataset,
        batch_size=min(config.batch_size, len(dataset)),
        shuffle=True,
        drop_last=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(config.seed),
    )

    model = build(config.base_model, len(names))
    if config.pretrained:
        fresh = load_pretrained(model, fetch(CHECKPOINTS[config.base_model]))
        log.info("loaded pretrained weights; %d tensors start fresh for %d classes", fresh, len(names))
    optimizer, average = _optimizer(model, config), WeightAverage(model, config.ema_decay)

    out.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_ap, best_epoch, step, started = -1.0, 0, 0, time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_sum = 0.0
        for images, targets in loader:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate_at(step, len(loader), config)
            loss = model(images, targets)["total_loss"]
            if not torch.isfinite(loss):
                raise ObjdetError(f"the loss became {loss.item()} in epoch {epoch}; lower learning_rate")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            average.update(model)
            loss_sum += loss.item()
            step += 1
        record: dict[str, Any] = {"epoch": epoch, "loss": round(loss_sum / len(loader), 4)}
        if epoch % config.evaluate_every == 0 or epoch == config.epochs:
            # Validate the exported file, not the PyTorch model: the file is what gets used.
            with tempfile.TemporaryDirectory() as scratch:
                candidate = Path(scratch) / "candidate.onnx"
                export_onnx(average.model, names, config.input_size, candidate)
                scores = score_model(candidate, val_annotations, val_images, config.threads)
            record |= {"val_AP": scores["AP"], "val_AP50": scores["AP50"]}
            if scores["AP"] > best_ap:
                best_ap, best_epoch = scores["AP"], epoch
                save_weights(average.model, out / "best.safetensors")
        history.append(record)
        log.info("epoch %d/%d %s", epoch, config.epochs, {k: v for k, v in record.items() if k != "epoch"})

    load_weights(average.model, out / "best.safetensors")
    difference = export_onnx(average.model, names, config.input_size, out / "model.onnx")
    summary = {
        "classes": list(names),
        "best_epoch": best_epoch,
        "validation": score_model(out / "model.onnx", val_annotations, val_images, config.threads),
        "onnx_max_difference": difference,
        "minutes": round((time.perf_counter() - started) / 60, 1),
        "config": dataclasses.asdict(config),
        "history": history,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
