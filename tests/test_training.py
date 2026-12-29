"""Training, export and the round trip back through the inference code."""

import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs requirements-train.txt")

from conftest import SHAPES, make_shapes  # noqa: E402
from objdet.cli import main  # noqa: E402
from objdet.config import TrainConfig  # noqa: E402
from objdet.detector import Detector  # noqa: E402
from objdet.errors import InputError  # noqa: E402
from objdet.training.dataset import CocoDetection, collate  # noqa: E402
from objdet.training.network import build  # noqa: E402
from objdet.training.trainer import learning_rate_at  # noqa: E402


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    root = tmp_path_factory.mktemp("shapes")
    return make_shapes(root / "train", 64, seed=1), make_shapes(root / "val", 16, seed=2)


def test_parameter_counts_match_the_published_models():
    counts = {
        v: sum(p.numel() for p in build(v, 80).parameters()) / 1e6 for v in ("yolox-nano", "yolox-tiny")
    }
    assert counts == pytest.approx({"yolox-nano": 0.91, "yolox-tiny": 5.06}, abs=0.01)


def test_boxes_follow_the_pixels_through_augmentation(shapes):
    """Each shape has a colour the background never has, so its true box can be measured."""
    (images, annotations), _ = shapes
    torch.manual_seed(0)
    dataset = CocoDetection(images, annotations, 128, augment=True)
    checked = 0
    for index in range(len(dataset)):
        pixels, objects = dataset[index]
        bgr = pixels.numpy().transpose(1, 2, 0)
        spread = bgr.max(axis=2) - bgr.min(axis=2)
        ys, xs = np.nonzero(spread > 90)
        if not len(objects):
            continue
        _, cx, cy, w, h = objects[0].tolist()
        box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        assert box == pytest.approx((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), abs=2.5)
        checked += 1
    assert checked > 30


def test_collate_pads_images_without_objects():
    empty = (torch.zeros(3, 32, 32), torch.zeros(0, 5))
    images, targets = collate([empty, empty])
    assert (images.shape, targets.shape) == ((2, 3, 32, 32), (2, 1, 5))
    losses = build("yolox-nano", 2).train()(images, targets)
    assert torch.isfinite(losses["total_loss"])


def test_learning_rate_warms_up_then_decays():
    paths = dict.fromkeys(("train_images", "train_annotations", "val_images", "val_annotations"), "x")
    config = TrainConfig(**paths, epochs=10, learning_rate=1.0, warmup_epochs=1)
    rates = [learning_rate_at(step, 10, config) for step in range(100)]
    assert rates[0] == pytest.approx(0.01)
    assert max(rates) == rates[10] == pytest.approx(1.0)
    assert rates[10:] == sorted(rates[10:], reverse=True)
    assert rates[-1] == pytest.approx(0.05, abs=0.01)


def test_missing_training_image_is_reported_before_training(tmp_path):
    images, annotations = make_shapes(tmp_path, 2, seed=0)
    (images / "1.png").unlink()
    with pytest.raises(InputError, match=r"'1\.png' is missing"):
        CocoDetection(images, annotations, 128)


@pytest.mark.network
def test_train_export_detect_evaluate(shapes, nano, tmp_path, capsys):
    """The whole path on easy data. It shows that learning works, not how good the detector is."""
    (train_images, train_json), (val_images, val_json) = shapes
    out = tmp_path / "run"
    config = tmp_path / "train.yaml"
    config.write_text(
        f"train_images: {train_images}\ntrain_annotations: {train_json}\n"
        f"val_images: {val_images}\nval_annotations: {val_json}\noutput_dir: {out}\n"
        "input_size: 128\nepochs: 15\nbatch_size: 8\nlearning_rate: 0.0025\nevaluate_every: 5\n"
    )
    assert main(["train", "--config", str(config)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["classes"] == list(SHAPES)
    assert summary["history"][-1]["loss"] < 0.6 * summary["history"][0]["loss"]
    assert summary["validation"]["AP50"] > 0.8
    assert summary["onnx_max_difference"] < 0.001

    detector = Detector(out / "model.onnx", score_threshold=0.3)
    assert detector.class_names == SHAPES  # read from the file itself
    truth = json.loads(val_json.read_text())["annotations"]
    best = [detector.detect(cv2.imread(str(val_images / f"{a['image_id']}.png"))) for a in truth]
    right = sum(bool(b) and b[0].class_id == a["category_id"] - 1 for a, b in zip(truth, best, strict=True))
    assert right >= 0.8 * len(truth)

    capsys.readouterr()
    evaluate = ["evaluate", "--model", str(out / "model.onnx"), "--images", str(val_images)]
    assert main([*evaluate, "--annotations", str(val_json)]) == 0
    assert json.loads(capsys.readouterr().out)["AP50"] == summary["validation"]["AP50"]

    assert main(["train", "--config", str(config)]) == 2  # never overwrites a finished run
