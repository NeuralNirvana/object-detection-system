"""COCO-format detection dataset with light augmentation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..errors import InputError
from ..evaluation import load_annotations
from ..media import read_image
from ..preprocess import PAD_VALUE, letterbox


class CocoDetection(Dataset):
    """Yields (3, H, W) float images and (objects, 5) rows of class, centre x, centre y, w, h."""

    def __init__(
        self,
        images: Path,
        annotations: Path,
        input_size: int,
        *,
        augment: bool = False,
        class_names: tuple[str, ...] | None = None,
    ) -> None:
        coco = load_annotations(annotations)
        categories = sorted(coco.loadCats(coco.getCatIds()), key=lambda c: c["id"])
        self.class_names = tuple(c["name"] for c in categories)
        if not self.class_names:
            raise InputError(f"'{annotations.name}' defines no categories")
        if class_names is not None and class_names != self.class_names:
            raise InputError("the training and validation files must define the same categories")
        class_of = {c["id"]: i for i, c in enumerate(categories)}
        self._images, self._size, self._augment = images, input_size, augment
        self._items: list[tuple[str, np.ndarray]] = []
        for info in coco.loadImgs(sorted(coco.getImgIds())):
            if not (images / info["file_name"]).is_file():
                raise InputError(f"image '{Path(info['file_name']).name}' is missing")
            rows = []
            for a in coco.loadAnns(coco.getAnnIds(imgIds=info["id"], iscrowd=False)):
                x, y, w, h = a["bbox"]
                if w >= 1 and h >= 1:
                    rows.append((class_of[a["category_id"]], x, y, x + w, y + h))
            self._items.append((info["file_name"], np.asarray(rows, np.float32).reshape(-1, 5)))
        if not self._items:
            raise InputError(f"'{annotations.name}' lists no images")

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        name, objects = self._items[index]
        image, objects = read_image(self._images / name), objects.copy()
        if self._augment:
            image, objects = _flip(image, objects)
            image, objects = _scale_and_shift(image, objects, self._size)
            image = _jitter_color(image)
        else:
            image, scale = letterbox(image, (self._size, self._size))
            objects[:, 1:] *= scale
        x1, y1, x2, y2 = objects[:, 1:].T
        rows = np.stack((objects[:, 0], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), axis=1)
        pixels = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)
        return torch.from_numpy(pixels), torch.from_numpy(rows.astype(np.float32))


# Augmentation draws from torch's generator, so one seed reproduces a whole run.
def _uniform(low: float, high: float) -> float:
    return low + (high - low) * torch.rand(1).item()


def _flip(image: np.ndarray, objects: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if torch.rand(1).item() < 0.5:
        image = image[:, ::-1]
        objects[:, [1, 3]] = image.shape[1] - objects[:, [3, 1]]
    return image, objects


def _scale_and_shift(image: np.ndarray, objects: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Zoom between 0.7x and 1.4x and move the image inside the square input."""
    height, width = image.shape[:2]
    scale = min(size / height, size / width) * _uniform(0.7, 1.4)
    spare_x, spare_y = size - width * scale, size - height * scale
    shift_x = _uniform(min(0, spare_x), max(0, spare_x))
    shift_y = _uniform(min(0, spare_y), max(0, spare_y))
    matrix = np.array([[scale, 0, shift_x], [0, scale, shift_y]], np.float32)
    border = (PAD_VALUE,) * 3
    image = cv2.warpAffine(np.ascontiguousarray(image), matrix, (size, size), borderValue=border)
    before = np.prod(objects[:, 3:] - objects[:, 1:3], axis=1) * scale**2
    objects[:, 1:] = objects[:, 1:] * scale + [shift_x, shift_y] * 2
    objects[:, 1:] = objects[:, 1:].clip(0, size)
    sides = objects[:, 3:] - objects[:, 1:3]
    # Drop objects that were mostly cut off: a sliver at the edge is not a fair example.
    visible = np.prod(sides, axis=1) > 0.3 * before
    return image, objects[visible & (sides >= 2).all(axis=1)]


def _jitter_color(image: np.ndarray) -> np.ndarray:
    hue, sat, val = (_uniform(-1, 1) * limit for limit in (5, 30, 30))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + int(hue)) % 180
    hsv[..., 1] = (hsv[..., 1] + int(sat)).clip(0, 255)
    hsv[..., 2] = (hsv[..., 2] + int(val)).clip(0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def collate(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack images and pad the object lists with zeros, which the YOLOX loss skips."""
    images, objects = zip(*batch, strict=True)
    targets = torch.zeros(len(batch), max(1, max(len(o) for o in objects)), 5)
    for i, rows in enumerate(objects):
        targets[i, : len(rows)] = rows
    return torch.stack(images), targets
