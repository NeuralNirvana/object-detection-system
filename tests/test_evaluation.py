"""Evaluation must give full marks to a perfect detector and none to a useless one."""

import json

import pytest

from conftest import SHAPES, make_shapes
from objdet.errors import InputError
from objdet.evaluation import evaluate
from objdet.types import Detection


def oracle(annotations, *, shift=0.0, swap=False):
    """A fake detector that answers from the labels, image by image."""
    document = json.loads(annotations.read_text())
    answers = iter(sorted(document["annotations"], key=lambda a: a["image_id"]))

    def detect(_image):
        a = next(answers)
        x, y, w, h = a["bbox"]
        c = a["category_id"] - 1
        c = 1 - c if swap else c
        return [Detection(SHAPES[c], c, 0.9, x + shift, y, x + shift + w, y + h)]

    return detect


@pytest.fixture
def data(tmp_path):
    return make_shapes(tmp_path, 12, seed=1)


def test_perfect_detector_scores_one(data):
    images, annotations = data
    report = evaluate(oracle(annotations), SHAPES, annotations, images)
    assert (report["images"], report["objects"]) == (12, 12)
    assert report["AP"] == report["AP50"] == 1.0
    assert report["per_class_AP50"] == {"circle": 1.0, "square": 1.0}


def test_shifted_boxes_pass_at_50_but_not_at_stricter_overlap(data):
    images, annotations = data
    report = evaluate(oracle(annotations, shift=8), SHAPES, annotations, images)
    assert report["AP50"] == 1.0
    assert report["AP"] < 0.7


def test_wrong_class_or_no_detections_score_zero(data):
    images, annotations = data
    assert evaluate(oracle(annotations, swap=True), SHAPES, annotations, images)["AP"] == 0
    assert evaluate(lambda _: [], SHAPES, annotations, images)["AP50"] == 0


def test_limit_does_not_count_unseen_images_as_misses(data):
    images, annotations = data
    report = evaluate(oracle(annotations), SHAPES, annotations, images, limit=4)
    assert (report["images"], report["AP"]) == (4, 1.0)


def test_classes_are_matched_by_name_not_by_position(data):
    images, annotations = data
    reversed_names = SHAPES[::-1]

    base = oracle(annotations)

    def detect(image):
        (d,) = base(image)
        return [Detection(d.label, 1 - d.class_id, d.score, d.x1, d.y1, d.x2, d.y2)]

    assert evaluate(detect, reversed_names, annotations, images)["AP"] == 1.0
    with pytest.raises(InputError, match="no class for: square"):
        evaluate(detect, ("circle",), annotations, images)


def test_a_file_that_is_not_coco_is_rejected(tmp_path):
    path = tmp_path / "a.json"
    path.write_text('{"images": []}')
    with pytest.raises(InputError, match="not a COCO annotation file"):
        evaluate(lambda _: [], SHAPES, path, tmp_path)
