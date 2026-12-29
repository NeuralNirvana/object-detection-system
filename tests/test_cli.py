"""The command line with the real model: detections, files, exit codes and privacy."""

import csv
import json
import logging
import shutil

import cv2
import numpy as np
import pytest

from objdet import pipeline
from objdet.cli import main
from objdet.detector import Detector
from objdet.errors import ModelError

pytestmark = pytest.mark.network


def run(*args) -> int:
    return main([str(a) for a in args])


def make_video(path, image, frames=6) -> None:
    height, width = image.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (width, height))
    for i in range(frames):
        writer.write(np.roll(image, 4 * i, axis=1))
    writer.release()


def test_one_image(nano, examples, tmp_path):
    assert run("image", examples / "coffee.jpg", "--model", nano, "--out", tmp_path) == 0
    document = json.loads((tmp_path / "detections.json").read_text())
    (image,) = document["images"]
    cup = next(d for d in image["detections"] if d["label"] == "cup")
    assert cup["score"] > 0.8
    # The cup fills the middle of the photo.
    assert cup["box"]["x1"] == pytest.approx(162, abs=10)
    assert cup["box"]["x2"] == pytest.approx(421, abs=10)
    annotated = cv2.imread(str(tmp_path / image["annotated"]))
    assert annotated.shape == (image["height"], image["width"], 3)
    assert np.abs(annotated.astype(int) - cv2.imread(str(examples / "coffee.jpg"))).max() > 100
    rows = list(csv.DictReader((tmp_path / "detections.csv").open()))
    assert [r["label"] for r in rows] == [d["label"] for d in image["detections"]]


def test_folder_with_a_broken_file_still_processes_the_rest(nano, examples, tmp_path, capsys):
    source = tmp_path / "in"
    (source / "sub").mkdir(parents=True)
    shutil.copy(examples / "cat.jpg", source / "same.jpg")
    cv2.imwrite(str(source / "same.png"), cv2.imread(str(examples / "coffee.jpg")))
    shutil.copy(examples / "cat.jpg", source / "sub" / "same.jpg")
    (source / "broken.jpg").write_bytes(b"not an image")
    (source / "empty.png").touch()
    (source / "notes.txt").write_text("ignored")
    assert run("image", source, "--model", nano, "--out", tmp_path / "out") == 1
    document = json.loads((tmp_path / "out" / "detections.json").read_text())
    assert [i["source"] for i in document["images"]] == ["same.jpg", "same.png", "sub/same.jpg"]
    assert [e["source"] for e in document["errors"]] == ["broken.jpg", "empty.png"]
    assert len({i["annotated"] for i in document["images"]}) == 3
    assert all((tmp_path / "out" / i["annotated"]).is_file() for i in document["images"])
    assert "2 file(s) could not be read" in capsys.readouterr().err


def test_class_filter_and_threshold(nano, examples, tmp_path):
    args = ("image", examples / "coffee.jpg", "--model", nano, "--out", tmp_path)
    assert run(*args, "--classes", "cup") == 0
    rows = list(csv.DictReader((tmp_path / "detections.csv").open()))
    assert {r["label"] for r in rows} == {"cup"}
    assert run(*args, "--score", "1") == 0
    assert list(csv.DictReader((tmp_path / "detections.csv").open())) == []


def test_video(nano, examples, tmp_path):
    clip = tmp_path / "clip.mp4"
    make_video(clip, cv2.imread(str(examples / "coffee.jpg")))
    assert run("video", clip, "--model", nano, "--out", tmp_path / "out", "--every", 2) == 0
    document = json.loads((tmp_path / "out" / "detections.json").read_text())
    assert document["frames_read"] == 6
    assert [f["frame"] for f in document["frames"]] == [0, 2, 4]
    assert all("cup" in {d["label"] for d in f["detections"]} for f in document["frames"])
    capture = cv2.VideoCapture(str(tmp_path / "out" / "annotated.mp4"))
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 6
    assert (capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (600, 400)
    assert not list((tmp_path / "out").glob(".partial-*"))


def test_webcam_reads_frames_and_does_not_record_by_default(nano, examples, tmp_path, monkeypatch):
    """A fake camera stands in for the hardware: the same reader, fed from a file."""
    clip = tmp_path / "clip.mp4"
    make_video(clip, cv2.imread(str(examples / "coffee.jpg")))
    real = cv2.VideoCapture
    monkeypatch.setattr(cv2, "VideoCapture", lambda source: real(str(clip) if source == 0 else source))
    out = tmp_path / "out"
    assert run("webcam", "--no-window", "--max-frames", 3, "--model", nano, "--out", out) == 0
    document = json.loads((out / "detections.json").read_text())
    assert (document["source"], document["frames_read"]) == ("camera", 3)
    assert not (out / "annotated.mp4").exists()


def test_missing_camera_has_its_own_exit_code(tmp_path, capsys):
    assert run("webcam", "--camera", 99, "--no-window", "--out", tmp_path) == 3
    assert "camera 99 could not be opened" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["image", "missing.jpg"], "was not found"),
        (["image", "{here}"], "no images found"),
        (["image", "{here}/a.txt"], "not a supported image type"),
        (["video", "{here}/a.txt"], "not a readable video"),
        (["video", "{here}/a.txt", "--every", "0"], "at least 1"),
        (["image", "{cat}", "--model", "{here}/a.txt"], "unknown model"),
        (["image", "{cat}", "--model", "{here}/bad.onnx"], "not a readable ONNX model"),
        (["image", "{cat}", "--classes", "unicorn"], "no class named: unicorn"),
        (["image", "{cat}", "--score", "2"], "between 0 and 1"),
    ],
)
def test_user_mistakes_exit_2_without_leaking_paths(nano, examples, tmp_path, capsys, args, message):
    here = tmp_path / "secret-folder"
    here.mkdir()
    if args != ["image", "{here}"]:
        (here / "a.txt").write_text("x")
        (here / "bad.onnx").write_bytes(b"x")
    args = [a.format(here=here, cat=examples / "cat.jpg") for a in args]
    if "--model" not in args:
        args += ["--model", str(nano)]
    assert run(*args, "--out", tmp_path / "out") == 2
    error = capsys.readouterr().err
    assert message in error
    assert str(tmp_path) not in error


def test_output_inside_the_input_folder_is_refused(nano, examples, tmp_path, capsys):
    shutil.copy(examples / "cat.jpg", tmp_path)
    assert run("image", tmp_path, "--model", nano, "--out", tmp_path / "out") == 2
    assert "outside the input folder" in capsys.readouterr().err


def test_results_and_logs_hold_no_absolute_paths(nano, examples, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    source = tmp_path / "in"
    source.mkdir()
    shutil.copy(examples / "cat.jpg", source / "=cat.jpg")
    (source / "bad.jpg").write_bytes(b"x")
    run("image", source, "--model", nano, "--out", tmp_path / "out")
    written = "".join((tmp_path / "out" / f"detections.{s}").read_text() for s in ("json", "csv"))
    assert str(tmp_path) not in written + caplog.text
    assert "\n'=cat.jpg," in written  # a spreadsheet must not run it as a formula


def test_a_failed_video_run_leaves_no_video(nano, examples, tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    make_video(clip, cv2.imread(str(examples / "coffee.jpg")))

    def explode(*_):
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "draw", explode)
    with pytest.raises(RuntimeError):
        run("video", clip, "--model", nano, "--out", tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []


def test_detector_rejects_an_onnx_file_that_is_not_yolox(tmp_path):
    onnx = pytest.importorskip("onnx")
    tensor = onnx.helper.make_tensor_value_info
    kind = onnx.TensorProto.FLOAT
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["x"], ["y"])],
        "identity",
        [tensor("x", kind, [1, 3, 64, 64])],
        [tensor("y", kind, [1, 3, 64, 64])],
    )
    path = tmp_path / "identity.onnx"
    onnx.save(
        onnx.helper.make_model(graph, ir_version=8, opset_imports=[onnx.helper.make_opsetid("", 17)]), path
    )
    with pytest.raises(ModelError, match="not a YOLOX model"):
        Detector(path)
