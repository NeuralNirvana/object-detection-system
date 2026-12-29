"""PyTorch to ONNX, with a check that both give the same answer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .._yolox import YOLOX
from ..detector import CLASS_NAMES_KEY
from ..errors import ModelError

TOLERANCE = 1e-3  # relative, so that it measures the export and not the size of the outputs


def export_onnx(model: YOLOX, class_names: tuple[str, ...], size: int, path: Path) -> float:
    """Write the model in the format Detector reads. Returns the largest relative output difference."""
    was_training, model.head.decode_in_inference = model.training, False
    model.eval()
    example = torch.randint(0, 256, (1, 3, size, size), generator=torch.Generator().manual_seed(0)).float()
    try:
        with torch.no_grad():
            expected = model(example).numpy()
            torch.onnx.export(
                model, example, str(path), input_names=["images"], output_names=["output"], opset_version=17
            )
    finally:
        model.head.decode_in_inference = True
        model.train(was_training)
    graph = onnx.load(str(path))
    onnx.helper.set_model_props(graph, {CLASS_NAMES_KEY: json.dumps(class_names)})
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"images": example.numpy()})[0]
    difference = float((np.abs(actual - expected) / np.maximum(1, np.abs(expected))).max())
    if difference > TOLERANCE:
        path.unlink()
        raise ModelError(f"the ONNX export differs from PyTorch by {difference:.2%}")
    return difference
