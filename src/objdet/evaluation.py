"""COCO metrics, computed by the reference implementation (pycocotools)."""

from __future__ import annotations

import contextlib
import io
import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .errors import InputError
from .media import read_image
from .types import Detection

log = logging.getLogger(__name__)
STAT_NAMES = ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")
# Low, as in COCO evaluation: average precision needs the weak detections too.
EVAL_SCORE_THRESHOLD = 0.01
EVAL_IOU_THRESHOLD = 0.65


def load_annotations(path: Path) -> Any:
    from pycocotools.coco import COCO

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        for key in ("images", "annotations", "categories"):
            if not isinstance(document[key], list):
                raise TypeError(key)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise InputError(f"'{path.name}' is not a COCO annotation file") from error
    coco = COCO()
    coco.dataset = document
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def category_ids(coco: Any, class_names: Sequence[str]) -> dict[int, int]:
    """Map model class ids to dataset category ids, by name."""
    by_name = {c["name"]: c["id"] for c in coco.loadCats(coco.getCatIds())}
    if missing := sorted(set(by_name) - set(class_names)):
        raise InputError(f"the model has no class for: {', '.join(missing[:5])}")
    return {i: by_name[name] for i, name in enumerate(class_names) if name in by_name}


def evaluate(
    detect: Callable[[np.ndarray], list[Detection]],
    class_names: Sequence[str],
    annotations: Path,
    images: Path,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run `detect` over a COCO-format dataset. Values are fractions; -1 means no such objects."""
    from pycocotools.cocoeval import COCOeval

    coco = load_annotations(annotations)
    to_category = category_ids(coco, class_names)
    image_ids = sorted(coco.getImgIds())[:limit]
    if not image_ids:
        raise InputError(f"'{annotations.name}' lists no images")
    predictions = []
    for n, info in enumerate(coco.loadImgs(image_ids), start=1):
        for d in detect(read_image(images / info["file_name"])):
            if d.class_id in to_category:
                predictions.append(
                    {
                        "image_id": info["id"],
                        "category_id": to_category[d.class_id],
                        "bbox": [d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1],
                        "score": d.score,
                    }
                )
        if n % 500 == 0:
            log.info("evaluated %d of %d images", n, len(image_ids))

    objects = len(coco.getAnnIds(imgIds=image_ids, iscrowd=False))
    report: dict[str, Any] = {"images": len(image_ids), "objects": objects}
    if not predictions:  # pycocotools cannot score an empty list
        return report | dict.fromkeys(STAT_NAMES, 0.0) | {"per_class_AP50": {}}
    with contextlib.redirect_stdout(io.StringIO()):
        scorer = COCOeval(coco, coco.loadRes(predictions), "bbox")
        scorer.params.imgIds = image_ids
        scorer.evaluate()
        scorer.accumulate()
        scorer.summarize()
    report |= {k: round(float(v), 4) for k, v in zip(STAT_NAMES, scorer.stats[:6], strict=True)}
    # precision has axes [IoU, recall, class, area, max detections]
    at_50 = scorer.eval["precision"][0, :, :, 0, -1]
    names = {c["id"]: c["name"] for c in coco.loadCats(scorer.params.catIds)}
    report["per_class_AP50"] = {
        names[cat]: round(float(at_50[:, k][at_50[:, k] > -1].mean()), 4)
        for k, cat in enumerate(scorer.params.catIds)
        if (at_50[:, k] > -1).any()
    }
    return report
