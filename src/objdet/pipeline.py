"""The image, video and webcam runs behind the command line."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from . import results
from .annotate import draw
from .config import DetectConfig
from .detector import Detector
from .errors import ConfigError, InputError
from .live import watch
from .media import VideoSink, VideoSource, find_images, read_image, write_image
from .models import resolve
from .tracking import Tracker
from .types import Detection

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Summary:
    """What a run did."""

    processed: int
    failed: int
    detections: int
    ms_per_image: float


def build_detector(config: DetectConfig) -> Detector:
    return Detector(
        resolve(config.model),
        score_threshold=config.score_threshold,
        iou_threshold=config.iou_threshold,
        max_detections=config.max_detections,
        threads=config.threads,
        only=config.classes,
        ignore=config.ignore,
    )


def run_images(source: Path, out: Path, config: DetectConfig) -> Summary:
    """Annotate one image or a folder of images. One bad file does not stop the others."""
    paths = find_images(source)
    root = source if source.is_dir() else source.parent
    if source.is_dir() and out.resolve().is_relative_to(source.resolve()):
        raise InputError("the output folder must be outside the input folder")
    detector = build_detector(config)
    images, rows, errors, seconds = [], [], [], 0.0
    for path in paths:
        name = path.relative_to(root).as_posix()
        try:
            image = read_image(path)
        except InputError as error:
            log.warning("skipped: %s", error)
            errors.append({"source": name, "error": str(error)})
            continue
        start = time.perf_counter()
        found = detector.detect(image)
        seconds += time.perf_counter() - start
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
            "model": Path(config.model).name,
            "score_threshold": config.score_threshold,
            "images": images,
            "errors": errors,
        },
    )
    results.write_csv(out / "detections.csv", rows)
    return Summary(len(images), len(errors), len(rows), 1000 * seconds / max(1, len(images)))


def run_video(
    source: Path, out: Path, config: DetectConfig, *, every: int = 1, max_frames: int | None = None
) -> Summary:
    """Label a video file. With `every` = N, objects are detected on every Nth frame and followed
    in between. Only the analysed frames appear in the JSON and CSV."""
    if every < 1 or (max_frames is not None and max_frames < 1):
        raise ConfigError("--every and --max-frames must be at least 1")
    video = VideoSource(source)
    sink, finished = None, False
    log_of_frames, seconds, count = ResultLog(source.name), 0.0, 0
    try:
        detector = build_detector(config)
        tracker = Tracker(detector.class_names, config.score_threshold, confirm_after=0)
        sink = VideoSink(out / "annotated.mp4", video.fps, video.width, video.height)
        for index, frame in enumerate(video.frames()):
            if max_frames is not None and index >= max_frames:
                break
            moment = index / video.fps
            if index % every == 0:
                start = time.perf_counter()
                tracker.update(detector.candidates(frame, tracker.lowest_useful_score), moment)
                seconds += time.perf_counter() - start
                log_of_frames.add(index, tracker.visible(moment, video.width, video.height))
            sink.write(draw(frame, tracker.visible(moment, video.width, video.height)))
            count += 1
        finished = True
    finally:
        video.close()
        if sink:
            sink.close(keep=finished)
    log_of_frames.save(out, config, video, count)
    analysed = len(log_of_frames.frames)
    return Summary(count, 0, len(log_of_frames.rows), 1000 * seconds / max(1, analysed))


def run_webcam(
    camera: int,
    out: Path,
    config: DetectConfig,
    *,
    save_video: bool = False,
    max_frames: int | None = None,
    show: bool = True,
) -> tuple[Summary, float]:
    """Returns the summary and the frames shown per second."""
    if max_frames is not None and max_frames < 1:
        raise ConfigError("--max-frames must be at least 1")
    log_of_frames = ResultLog("camera")
    record_to = out / "annotated.mp4" if save_video else None
    video, shown, fps, seconds = watch(
        camera, config, log_of_frames.add, record_to=record_to, max_frames=max_frames, show=show
    )
    log_of_frames.save(out, config, video, shown)
    return Summary(shown, 0, len(log_of_frames.rows), 1000 * seconds), fps


class ResultLog:
    """Collects the objects of each analysed frame and writes them as JSON and CSV."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.frames: list[dict] = []
        self.rows: list[tuple[str, int, Detection]] = []

    def add(self, index: int, objects: list[Detection]) -> None:
        self.frames.append({"frame": index, "detections": [d.as_dict() for d in objects]})
        self.rows += [(self.source, index, d) for d in objects]

    def save(self, out: Path, config: DetectConfig, video: VideoSource, count: int) -> None:
        results.write_json(
            out / "detections.json",
            {
                "model": Path(config.model).name,
                "score_threshold": config.score_threshold,
                "source": self.source,
                "fps": round(video.fps, 3),
                "width": video.width,
                "height": video.height,
                "frames_read": count,
                "frames": self.frames,
            },
        )
        results.write_csv(out / "detections.csv", self.rows)
