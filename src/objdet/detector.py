"""Inference with ONNX Runtime on the CPU."""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .errors import ConfigError, InputError, ModelError
from .labels import COCO_CLASSES
from .postprocess import STRIDES, decode, merge_classes, prediction_count, select
from .preprocess import to_blob
from .tracking import Candidate
from .types import Detection

# Key written into the ONNX metadata by training/export.py.
CLASS_NAMES_KEY = "objdet_class_names"


class Detector:
    """Loads a YOLOX model in ONNX format and runs it on BGR images."""

    def __init__(
        self,
        model_path: Path,
        *,
        score_threshold: float = 0.4,
        iou_threshold: float = 0.45,
        max_detections: int = 100,
        threads: int = 0,
        only: Collection[str] = (),
        ignore: Collection[str] = (),
        input_size: tuple[int, int] | None = None,
    ) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # 0 lets ONNX Runtime choose
        options.log_severity_level = 3
        try:
            source = str(model_path) if input_size is None else _resized(model_path, input_size)
            self._session = ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])
        except Exception as error:  # ONNX Runtime raises several unrelated types here
            raise ModelError(f"'{model_path.name}' is not a readable ONNX model") from error

        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.input_size, class_count = self._check_shapes(model_path.name)
        self.class_names = self._class_names(model_path.name, class_count)
        if unknown := sorted({*only, *ignore} - set(self.class_names)):
            raise ConfigError(f"the model has no class named: {', '.join(unknown)}")
        self._allowed = np.array([(not only or n in only) and n not in ignore for n in self.class_names])

    def _check_shapes(self, name: str) -> tuple[tuple[int, int], int]:
        inputs, outputs = self._session.get_inputs(), self._session.get_outputs()
        problem = ModelError(f"'{name}' is not a YOLOX model with a fixed input size and undecoded output")
        if len(inputs) != 1 or len(outputs) != 1:
            raise problem
        shape, out = inputs[0].shape, outputs[0].shape
        if len(shape) != 4 or shape[1] != 3 or len(out) != 3:
            raise problem
        if not all(isinstance(v, int) for v in (*shape[2:], *out[1:])):
            raise problem
        size = (shape[2], shape[3])
        if out[1] != prediction_count(size) or out[2] < 6:
            raise problem
        self._input_name = inputs[0].name
        return size, out[2] - 5

    def _class_names(self, name: str, count: int) -> tuple[str, ...]:
        stored = self._session.get_modelmeta().custom_metadata_map.get(CLASS_NAMES_KEY)
        names = tuple(json.loads(stored)) if stored else COCO_CLASSES
        if len(names) != count:
            raise ModelError(f"'{name}' outputs {count} classes but has {len(names)} class names")
        return names

    def detect(self, image: np.ndarray, *, score_threshold: float | None = None) -> list[Detection]:
        """Detect objects in one BGR uint8 image, best score first."""
        boxes, scores = self._run(image)
        index = select(
            boxes,
            scores,
            self.score_threshold if score_threshold is None else score_threshold,
            self.iou_threshold,
            self.max_detections,
        )
        return [
            Detection(self.class_names[c], int(c), float(scores[i, c]), *(float(v) for v in boxes[i]))
            for i in index
            if _has_area(boxes[i])
            for c in [scores[i].argmax()]
        ]

    def candidates(self, image: np.ndarray, score_threshold: float) -> list[Candidate]:
        """Boxes with their scores for every class, for a tracker to decide on. One box per object."""
        boxes, scores = self._run(image)
        index = select(boxes, scores, score_threshold, self.iou_threshold, self.max_detections)
        index = merge_classes(boxes, index)
        return [Candidate(boxes[i], scores[i]) for i in index if _has_area(boxes[i])]

    def _run(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Every raw box in image pixels, and its scores."""
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or 0 in image.shape:
            raise InputError("expected a non-empty 8-bit colour image")
        blob, scale = to_blob(image, self.input_size)
        output = self._session.run(None, {self._input_name: blob})[0][0]
        boxes, scores = decode(output, self.input_size)
        height, width = image.shape[:2]
        return np.clip(boxes / scale, 0, [width, height, width, height]), scores * self._allowed


def _has_area(box: np.ndarray) -> bool:
    """False for a box that lies entirely in the padding."""
    return bool(box[2] > box[0] and box[3] > box[1])


def _resized(model_path: Path, size: tuple[int, int]) -> bytes:
    """The model with another input size. YOLOX is fully convolutional, so its weights still fit."""
    if any(side % STRIDES[-1] for side in size):
        raise ConfigError(f"both sides of the input size must be multiples of {STRIDES[-1]}")
    import onnx

    model = onnx.load(str(model_path))
    dims = model.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_value, dims[3].dim_value = size
    model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = prediction_count(size)
    del model.graph.value_info[:]
    return model.SerializeToString()
