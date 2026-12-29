"""Raw network output to boxes: decode the grid, threshold, suppress duplicates."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

STRIDES = (8, 16, 32)
MAX_CANDIDATES = 3000  # bounds the cost of suppression at very low score thresholds


@lru_cache(maxsize=8)
def _grid(size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Cell offsets and strides for every prediction, in the network's output order."""
    cells, strides = [], []
    for stride in STRIDES:
        rows, cols = size[0] // stride, size[1] // stride
        ys, xs = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        cells.append(np.stack((xs, ys), axis=2).reshape(-1, 2))
        strides.append(np.full((rows * cols, 1), stride))
    return (
        np.concatenate(cells).astype(np.float32),
        np.concatenate(strides).astype(np.float32),
    )


def prediction_count(size: tuple[int, int]) -> int:
    """How many predictions a model with this input size must output."""
    return sum((size[0] // s) * (size[1] // s) for s in STRIDES)


def decode(output: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(N, 5 + classes) raw output to (N, 4) corner boxes and (N, classes) scores."""
    cells, strides = _grid(size)
    centers = (output[:, :2] + cells) * strides
    sizes = np.exp(np.clip(output[:, 2:4], None, 20.0)) * strides
    boxes = np.concatenate((centers - sizes / 2, centers + sizes / 2), axis=1)
    return boxes, output[:, 4:5] * output[:, 5:]


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression. Returns kept indices, best score first."""
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(best)
        inter_w = np.minimum(x2[best], x2[rest]) - np.maximum(x1[best], x1[rest])
        inter_h = np.minimum(y2[best], y2[rest]) - np.maximum(y1[best], y1[rest])
        inter = np.maximum(0, inter_w) * np.maximum(0, inter_h)
        union = areas[best] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def select(
    boxes: np.ndarray,
    scores: np.ndarray,
    score_threshold: float,
    iou_threshold: float,
    max_detections: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep each box's best class, drop weak boxes, then suppress duplicates within each class.

    Returns boxes, scores and class ids, best score first.
    """
    class_ids = scores.argmax(axis=1)
    best = scores[np.arange(len(scores)), class_ids]
    mask = (best >= score_threshold) & np.isfinite(boxes).all(axis=1)
    boxes, best, class_ids = boxes[mask], best[mask], class_ids[mask]
    if len(best) > MAX_CANDIDATES:
        top = np.argsort(-best, kind="stable")[:MAX_CANDIDATES]
        boxes, best, class_ids = boxes[top], best[top], class_ids[top]
    kept = [
        np.flatnonzero(class_ids == c)[nms(boxes[class_ids == c], best[class_ids == c], iou_threshold)]
        for c in np.unique(class_ids)
    ]
    if not kept:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    index = np.concatenate(kept)
    index = index[np.argsort(-best[index], kind="stable")][:max_detections]
    return boxes[index], best[index], class_ids[index]
