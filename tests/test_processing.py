"""Pre- and post-processing, checked against values worked out by hand."""

import numpy as np
import pytest

from objdet.annotate import draw
from objdet.labels import COCO_CLASSES
from objdet.postprocess import decode, merge_classes, nms, prediction_count, select
from objdet.preprocess import PAD_VALUE, letterbox, to_blob
from objdet.types import Detection


def test_coco_has_80_unique_names_in_model_order():
    assert len(COCO_CLASSES) == len(set(COCO_CLASSES)) == 80
    assert (COCO_CLASSES[0], COCO_CLASSES[15], COCO_CLASSES[79]) == ("person", "cat", "toothbrush")


@pytest.mark.parametrize(
    ("height", "width", "scale", "content"),
    [(200, 400, 0.5, (100, 200)), (400, 200, 0.5, (200, 100)), (50, 100, 2.0, (100, 200))],
)
def test_letterbox_keeps_the_aspect_ratio_and_pads_bottom_right(height, width, scale, content):
    padded, got = letterbox(np.zeros((height, width, 3), np.uint8), (200, 200))
    assert got == scale
    assert padded.shape == (200, 200, 3)
    assert not padded[: content[0], : content[1]].any()
    assert (padded[content[0] :] == PAD_VALUE).all()
    assert (padded[:, content[1] :] == PAD_VALUE).all()


def test_letterbox_survives_an_extremely_thin_image():
    padded, _ = letterbox(np.zeros((1, 5000, 3), np.uint8), (64, 64))
    assert padded.shape == (64, 64, 3)


def test_blob_keeps_bgr_order_and_the_0_to_255_range():
    image = np.full((32, 32, 3), (255, 10, 0), np.uint8)
    blob, _ = to_blob(image, (32, 32))
    assert blob.shape == (1, 3, 32, 32)
    assert blob.dtype == np.float32
    assert [blob[0, c, 0, 0] for c in range(3)] == [255, 10, 0]


def test_decode_places_boxes_on_the_right_grid_cell():
    size = (64, 64)
    raw = np.zeros((prediction_count(size), 6), np.float32)
    assert len(raw) == 64 + 16 + 4
    raw[9] = [0.5, 0.25, np.log(2), np.log(4), 0.5, 0.8]  # stride 8, column 1, row 1
    raw[64 + 16 + 3] = [0, 0, 0, 0, 1, 1]  # stride 32, column 1, row 1
    boxes, scores = decode(raw, size)
    assert boxes[9] == pytest.approx([12 - 8, 10 - 16, 12 + 8, 10 + 16])
    assert scores[9, 0] == pytest.approx(0.4)
    assert boxes[-1] == pytest.approx([16, 16, 48, 48])


def test_nms_keeps_the_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], np.float32)
    # The overlap of the first two is 90 / 110 = 0.818.
    assert nms(boxes, np.array([0.5, 0.9, 0.7]), 0.8).tolist() == [1, 2]
    assert nms(boxes, np.array([0.5, 0.9, 0.7]), 0.82).tolist() == [1, 2, 0]


def test_nms_handles_boxes_without_area():
    assert len(nms(np.zeros((3, 4), np.float32), np.array([0.3, 0.2, 0.1]), 0.5)) == 3


def test_select_does_not_merge_different_classes():
    boxes = np.array([[0, 0, 10, 10]] * 3, np.float32)
    scores = np.array([[0.9, 0], [0, 0.8], [0.7, 0]], np.float32)
    assert select(boxes, scores, 0.1, 0.5, 100).tolist() == [0, 1]


def test_select_applies_threshold_and_limit_and_drops_broken_boxes():
    boxes = np.array([[i * 20, 0, i * 20 + 10, 10] for i in range(5)], np.float32)
    boxes[0] = np.nan
    scores = np.array([[0.99], [0.8], [0.9], [0.7], [0.1]], np.float32)
    assert select(boxes, scores, 0.5, 0.5, 100).tolist() == [2, 1, 3]
    assert select(boxes, scores, 0.5, 0.5, 2).tolist() == [2, 1]
    assert select(boxes, scores, 1.0, 0.5, 100).tolist() == []
    assert select(boxes, 0 * scores, 0.0, 0.5, 100).tolist() == []


def test_merge_classes_keeps_the_stronger_of_two_names_for_one_object():
    phone, remote, table = [0, 0, 10, 20], [0, 0, 11, 20], [-50, -50, 90, 90]
    boxes = np.array([table, remote, phone], np.float32)
    assert merge_classes(boxes, np.array([2, 1, 0])).tolist() == [2, 0]
    assert merge_classes(boxes, np.zeros(0, np.int64)).tolist() == []


def test_draw_changes_a_copy_even_when_the_box_touches_every_edge():
    image = np.zeros((60, 80, 3), np.uint8)
    drawn = draw(image, [Detection("cat", 15, 0.9, 0, 0, 80, 60)])
    assert not image.any()
    assert drawn.any()
    assert drawn.shape == image.shape
