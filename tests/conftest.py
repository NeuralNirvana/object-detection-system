"""Shared fixtures. Test images are drawn by code; no test uses a photo of a person."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from objdet import models
from objdet.errors import ModelError

ROOT = Path(__file__).resolve().parents[1]
SHAPES = ("circle", "square")


@pytest.fixture(scope="session")
def examples() -> Path:
    return ROOT / "examples" / "images"


@pytest.fixture(scope="session")
def nano() -> Path:
    """The smallest real model (3.7 MB), downloaded once. Skips when there is no network."""
    try:
        return models.resolve("yolox-nano")
    except ModelError as error:
        if "could not download" in str(error):
            pytest.skip("no network and no local copy of yolox-nano")
        raise


def make_shapes(folder: Path, count: int, seed: int, size: int = 128) -> tuple[Path, Path]:
    """Write a tiny COCO-format dataset of circles and squares. Returns (images, annotations)."""
    rng = np.random.default_rng(seed)
    images_dir = folder / "images"
    images_dir.mkdir(parents=True)
    images, annotations = [], []
    for i in range(1, count + 1):
        canvas = rng.integers(90, 130, (size, size, 3), dtype=np.uint8)
        kind = int(rng.integers(2))
        half = int(rng.integers(16, 30))
        x, y = (int(v) for v in rng.integers(half + 2, size - half - 2, 2))
        if kind == 0:
            cv2.circle(canvas, (x, y), half, (30, 30, 230), cv2.FILLED)
        else:
            cv2.rectangle(canvas, (x - half, y - half), (x + half, y + half), (230, 200, 30), cv2.FILLED)
        cv2.imwrite(str(images_dir / f"{i}.png"), canvas)
        images.append({"id": i, "file_name": f"{i}.png", "width": size, "height": size})
        side = 2 * half + 1
        annotations.append(
            {
                "id": i,
                "image_id": i,
                "category_id": kind + 1,
                "bbox": [x - half, y - half, side, side],
                "area": side * side,
                "iscrowd": 0,
            }
        )
    document = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i, "name": n} for i, n in enumerate(SHAPES, start=1)],
    }
    path = folder / "annotations.json"
    path.write_text(json.dumps(document))
    return images_dir, path
