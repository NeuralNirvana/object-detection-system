"""Draw boxes, labels and scores."""

from __future__ import annotations

import colorsys
from collections.abc import Iterable

import cv2
import numpy as np

from .types import Detection


def class_color(class_id: int) -> tuple[int, int, int]:
    """A stable BGR colour per class. Golden-ratio steps keep neighbouring ids apart."""
    r, g, b = colorsys.hsv_to_rgb((class_id * 0.618034) % 1.0, 0.75, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def draw(image: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
    """Return a copy of `image` with every detection drawn on it."""
    canvas = image.copy()
    unit = max(image.shape[:2]) / 1000
    line, font_scale = max(2, round(2.5 * unit)), max(0.45, 0.7 * unit)
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, max(1, round(1.5 * unit))
    # Weakest first, so the strongest detection's label ends up on top.
    for d in sorted(detections, key=lambda d: d.score):
        color = class_color(d.class_id)
        x1, y1, x2, y2 = (round(v) for v in (d.x1, d.y1, d.x2, d.y2))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, line)
        text = f"{d.label} {d.score:.2f}"
        (tw, th), base = cv2.getTextSize(text, font, font_scale, thickness)
        tx = max(0, min(x1, canvas.shape[1] - tw - 4))
        ty = y1 if y1 - th - base - 4 >= 0 else min(canvas.shape[0], y1 + th + base + 4)
        cv2.rectangle(canvas, (tx, ty - th - base - 4), (tx + tw + 4, ty), color, cv2.FILLED)
        dark = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2] > 140
        ink = (0, 0, 0) if dark else (255, 255, 255)
        cv2.putText(canvas, text, (tx + 2, ty - base - 2), font, font_scale, ink, thickness, cv2.LINE_AA)
    return canvas
