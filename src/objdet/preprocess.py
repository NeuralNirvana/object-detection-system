"""Image to network input."""

from __future__ import annotations

import cv2
import numpy as np

PAD_VALUE = 114  # the grey YOLOX was trained with


def letterbox(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Resize to fit `size` (height, width) without distortion and pad the bottom and right.

    Returns the padded image and the scale, so boxes can be mapped back by dividing by it.
    """
    height, width = size
    scale = min(height / image.shape[0], width / image.shape[1])
    new_w = max(1, int(image.shape[1] * scale))
    new_h = max(1, int(image.shape[0] * scale))
    canvas = np.full((height, width, 3), PAD_VALUE, dtype=np.uint8)
    canvas[:new_h, :new_w] = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return canvas, scale


def to_blob(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """BGR uint8 image to a (1, 3, H, W) float32 array.

    YOLOX expects raw 0-255 BGR values. Scaling to 0-1 or swapping to RGB does not fail; it quietly
    lowers accuracy.
    """
    padded, scale = letterbox(image, size)
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32), scale
