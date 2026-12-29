"""The image, video and webcam runs behind the command line."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from . import results
from .annotate import draw
from .config import DetectConfig
from .detector import Detector
from .errors import ConfigError, InputError
from .media import VideoSink, VideoSource, find_images, read_image, write_image
from .models import resolve
from .types import Detection

log = logging.getLogger(__name__)
WINDOW = "objdet (press q to stop)"


@dataclass(frozen=True)
class Summary:
    """What a run did."""

    processed: int
    failed: int
    detections: int
    ms_per_image: float


class Runner:
    """A detector plus the class filter from the config."""

    def __init__(self, config: DetectConfig) -> None:
        self.model_name = Path(config.model).name
        self.detector = Detector(
            resolve(config.model),
            score_threshold=config.score_threshold,
            iou_threshold=config.iou_threshold,
            max_detections=config.max_detections,
            threads=config.threads,
        )
        if unknown := sorted(set(config.classes) - set(self.detector.class_names)):
            raise ConfigError(f"the model has no class named: {', '.join(unknown)}")
        self._wanted = set(config.classes)
        self._seconds, self._calls = 0.0, 0

    def detect(self, image) -> list[Detection]:
        start = time.perf_counter()
        found = self.detector.detect(image)
        self._seconds += time.perf_counter() - start
        self._calls += 1
        return [d for d in found if not self._wanted or d.label in self._wanted]

    @property
    def ms_per_image(self) -> float:
        return 1000 * self._seconds / max(1, self._calls)


def run_images(source: Path, out: Path, config: DetectConfig) -> Summary:
    """Annotate one image or a folder of images. One bad file does not stop the others."""
    paths = find_images(source)
    root = source if source.is_dir() else source.parent
    if source.is_dir() and out.resolve().is_relative_to(source.resolve()):
        raise InputError("the output folder must be outside the input folder")
    runner = Runner(config)
    images, rows, errors = [], [], []
    for path in paths:
        name = path.relative_to(root).as_posix()
        try:
            image = read_image(path)
        except InputError as error:
            log.warning("skipped: %s", error)
            errors.append({"source": name, "error": str(error)})
            continue
        found = runner.detect(image)
        # Other types keep their suffix too, so a.jpg and a.png do not overwrite each other.
        annotated = f"annotated/{name}" + ("" if path.suffix.lower() == ".jpg" else ".jpg")
        write_image(out / annotated, draw(image, found))
        rows += [(name, None, d) for d in found]
        images.append(
            {
                "source": name,
                "width": image.shape[1],
                "height": image.shape[0],
                "annotated": annotated,
                "detections": [d.as_dict() for d in found],
            }
        )
    results.write_json(
        out / "detections.json",
        {
            "model": runner.model_name,
            "score_threshold": config.score_threshold,
            "images": images,
            "errors": errors,
        },
    )
    results.write_csv(out / "detections.csv", rows)
    return Summary(len(images), len(errors), len(rows), runner.ms_per_image)


def run_video(
    source: Path | int,
    out: Path,
    config: DetectConfig,
    *,
    every: int = 1,
    max_frames: int | None = None,
    show: bool = False,
    save_video: bool = True,
) -> Summary:
    """Detect in a video file or a camera stream.

    With `every` = N, detection runs on every Nth frame and its boxes stay on screen until the next
    one. Only the frames that were actually analysed appear in the JSON and CSV.
    """
    if every < 1 or (max_frames is not None and max_frames < 1):
        raise ConfigError("--every and --max-frames must be at least 1")
    video = VideoSource(source)
    name = "camera" if isinstance(source, int) else source.name
    sink = None
    completed = False
    frames, rows, count = [], [], 0
    try:
        runner = Runner(config)
        if save_video:
            sink = VideoSink(out / "annotated.mp4", video.fps, video.width, video.height)
        found: list[Detection] = []
        try:
            for index, frame in enumerate(video.frames()):
                if max_frames is not None and index >= max_frames:
                    break
                if index % every == 0:
                    found = runner.detect(frame)
                    frames.append({"frame": index, "detections": [d.as_dict() for d in found]})
                    rows += [(name, index, d) for d in found]
                annotated = draw(frame, found) if (sink or show) else frame
                if sink:
                    sink.write(annotated)
                count += 1
                if show and _window_closed(annotated):
                    break
        except KeyboardInterrupt:  # Ctrl+C is the normal way to stop a camera
            log.info("stopped after %d frames", count)
        completed = True
    finally:
        video.close()
        if sink:
            sink.close(keep=completed)
        if show:
            cv2.destroyAllWindows()
    results.write_json(
        out / "detections.json",
        {
            "model": runner.model_name,
            "score_threshold": config.score_threshold,
            "source": name,
            "fps": round(video.fps, 3),
            "width": video.width,
            "height": video.height,
            "frames_read": count,
            "detected_every": every,
            "frames": frames,
        },
    )
    results.write_csv(out / "detections.csv", rows)
    return Summary(count, 0, len(rows), runner.ms_per_image)


def _window_closed(frame) -> bool:
    try:
        cv2.imshow(WINDOW, frame)
        return cv2.waitKey(1) & 0xFF == ord("q")
    except cv2.error as error:
        raise InputError("no display is available; run again with --no-window") from error
