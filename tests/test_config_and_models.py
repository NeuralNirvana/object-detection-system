"""Settings and model files: bad input must fail early, with a message that helps."""

from pathlib import Path

import pytest

from objdet import models
from objdet.config import DetectConfig, TrainConfig, load
from objdet.errors import ConfigError, ModelError

ROOT = Path(__file__).resolve().parents[1]


def test_command_line_beats_file_beats_default(tmp_path):
    file = tmp_path / "c.yaml"
    file.write_text("score_threshold: 0.6\niou_threshold: 0.3\n")
    config = load(DetectConfig, file, {"score_threshold": 0.7, "iou_threshold": None})
    assert (config.score_threshold, config.iou_threshold) == (0.7, 0.3)
    assert config.model == "yolox-tiny"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("score_treshold: 0.5", "unknown setting"),
        ("score_threshold: 1.5", "between 0 and 1"),
        ("score_threshold: .nan", "between 0 and 1"),
        ("score_threshold: high", "wrong type"),
        ("threads: true", "wrong type"),
        ("max_detections: 1.5", "wrong type"),
        ("classes: cat", "wrong type"),
        ("- a\n- b", "key: value"),
        ("model: [unclosed", "not valid YAML"),
        ("!!python/object/apply:os.system ['true']", "not valid YAML"),
    ],
)
def test_bad_config_is_rejected(tmp_path, text, message):
    file = tmp_path / "c.yaml"
    file.write_text(text)
    with pytest.raises(ConfigError, match=message):
        load(DetectConfig, file)


def test_train_config_lists_what_is_missing():
    with pytest.raises(ConfigError, match="train_annotations, train_images, val_annotations, val_images"):
        load(TrainConfig)


def test_input_size_must_fit_the_network():
    paths = dict.fromkeys(("train_images", "train_annotations", "val_images", "val_annotations"), "x")
    with pytest.raises(ConfigError, match="multiple of 32"):
        load(TrainConfig, None, {**paths, "input_size": 400})


def test_shipped_configs_load():
    assert load(DetectConfig, ROOT / "configs" / "detect.yaml") == DetectConfig()
    assert load(TrainConfig, ROOT / "configs" / "train_bccd.yaml").base_model == "yolox-nano"


def _remote(tmp_path, content=b"model", monkeypatch=None):
    source = tmp_path / "server"
    source.mkdir()
    (source / "m.onnx").write_bytes(content)
    monkeypatch.setattr(models, "_RELEASE", source.as_uri() + "/")
    return models.RemoteFile("m.onnx", models.sha256_of(source / "m.onnx"), 0.1)


def test_fetch_downloads_once_and_leaves_no_partial_file(tmp_path, monkeypatch):
    remote, target = _remote(tmp_path, monkeypatch=monkeypatch), tmp_path / "weights"
    path = models.fetch(remote, target)
    (tmp_path / "server" / "m.onnx").unlink()  # a second download would now fail
    assert models.fetch(remote, target) == path
    assert [p.name for p in target.iterdir()] == ["m.onnx"]


def test_fetch_refuses_a_tampered_download(tmp_path, monkeypatch):
    remote, target = _remote(tmp_path, monkeypatch=monkeypatch), tmp_path / "weights"
    (tmp_path / "server" / "m.onnx").write_bytes(b"evil")
    with pytest.raises(ModelError, match="corrupt"):
        models.fetch(remote, target)
    assert list(target.iterdir()) == []


def test_fetch_refuses_a_modified_local_file(tmp_path, monkeypatch):
    remote, target = _remote(tmp_path, monkeypatch=monkeypatch), tmp_path / "weights"
    models.fetch(remote, target).write_bytes(b"changed")
    with pytest.raises(ModelError, match="does not match the official file"):
        models.fetch(remote, target)


def test_fetch_explains_a_network_failure(tmp_path, monkeypatch):
    remote = _remote(tmp_path, monkeypatch=monkeypatch)
    (tmp_path / "server" / "m.onnx").unlink()
    with pytest.raises(ModelError, match="by hand"):
        models.fetch(remote, tmp_path / "weights")


@pytest.mark.parametrize(("name", "message"), [("yolox-xxl", "unknown model"), ("a.onnx", "not found")])
def test_unknown_model(name, message):
    with pytest.raises(ModelError, match=message):
        models.resolve(name)
