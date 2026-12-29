"""Inference with ONNX Runtime on the CPU."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .errors import InputError, ModelError
from .labels import COCO_CLASSES
from .postprocess import decode, prediction_count, select
from .preprocess import to_blob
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
    ) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # 0 lets ONNX Runtime choose
        options.log_severity_level = 3
        try:
            self._session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        except Exception as error:  # ONNX Runtime raises several unrelated types here
            raise ModelError(f"'{model_path.name}' is not a readable ONNX model") from error

        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.input_size, class_count = self._check_shapes(model_path.name)
        self.class_names = self._class_names(model_path.name, class_count)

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
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or 0 in image.shape:
            raise InputError("expected a non-empty 8-bit colour image")
        blob, scale = to_blob(image, self.input_size)
        output = self._session.run(None, {self._input_name: blob})[0][0]
        boxes, scores = decode(output, self.input_size)
        boxes, best, class_ids = select(
            boxes,
            scores,
            self.score_threshold if score_threshold is None else score_threshold,
            self.iou_threshold,
            self.max_detections,
        )
        height, width = image.shape[:2]
        boxes = np.clip(boxes / scale, 0, [width, height, width, height])
        return [
            Detection(self.class_names[c], int(c), float(s), *(float(v) for v in box))
            for box, s, c in zip(boxes, best, class_ids, strict=True)
            if box[2] > box[0] and box[3] > box[1]  # drop boxes that lie entirely in the padding
        ]
