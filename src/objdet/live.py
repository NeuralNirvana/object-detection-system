"""The webcam: shows every camera frame at once while detection runs beside it."""

from __future__ import annotations

import logging
import statistics
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .annotate import draw
from .config import DetectConfig
from .detector import Detector
from .errors import InputError
from .media import VideoSink, VideoSource
from .models import ONNX_MODELS, resolve
from .tracking import Tracker
from .types import Detection

log = logging.getLogger(__name__)

WINDOW = "objdet (press q to stop)"
CONFIRM_AFTER = 0.25  # seconds an object must be seen before it is shown
INPUT_SIDES = (640, 512, 416)
TARGET_SECONDS = 0.08


def live_detector(config: DetectConfig, frame: np.ndarray) -> Detector:
    """A detector shaped like the camera picture, as large as this computer can run smoothly."""
    if config.model not in ONNX_MODELS:
        return _detector(config, None)
    height, width = frame.shape[:2]
    for side in INPUT_SIDES:
        scale = side / max(height, width)
        size = tuple(max(32, round(v * scale / 32 + 0.49) * 32) for v in (height, width))
        detector = _detector(config, size)
        seconds = _speed(detector, frame)
        if seconds <= TARGET_SECONDS:
            break
    log.info("%s at %dx%d, %.0f ms per detection", config.model, size[1], size[0], 1000 * seconds)
    return detector


def _detector(config: DetectConfig, size: tuple[int, int] | None) -> Detector:
    return Detector(
        resolve(config.model),
        score_threshold=config.score_threshold,
        iou_threshold=config.iou_threshold,
        max_detections=config.max_detections,
        threads=config.threads,
        only=config.classes,
        ignore=config.ignore,
        input_size=size,
    )


def _speed(detector: Detector, frame: np.ndarray) -> float:
    times = []
    for _ in range(5):
        start = time.perf_counter()
        detector.candidates(frame, 0.3)
        times.append(time.perf_counter() - start)
    return statistics.median(times[1:])


class Latest:
    """Holds only the newest frame. A slow reader skips frames instead of falling behind."""

    def __init__(self) -> None:
        self._ready = threading.Condition()
        self._item: tuple[int, float, np.ndarray] | None = None
        self._closed = False

    def put(self, index: int, moment: float, frame: np.ndarray) -> None:
        with self._ready:
            self._item = (index, moment, frame)
            self._ready.notify_all()

    def close(self) -> None:
        with self._ready:
            self._closed = True
            self._ready.notify_all()

    def after(self, index: int) -> tuple[int, float, np.ndarray] | None:
        """Wait for a frame newer than `index`. None once the camera has stopped."""
        with self._ready:
            self._ready.wait_for(lambda: self._closed or (self._item and self._item[0] > index))
            if self._item and self._item[0] > index:
                return self._item
            return None


class LiveSession:
    """One thread reads the camera, one detects, and the caller's thread draws."""

    def __init__(self, video: VideoSource, detector: Detector, on_result: Callable) -> None:
        self._video, self._detector, self._on_result = video, detector, on_result
        self._latest, self._lock = Latest(), threading.Lock()
        self._tracker = Tracker(detector.class_names, detector.score_threshold, CONFIRM_AFTER)
        self._stopping = threading.Event()
        self._error: BaseException | None = None
        self._threads = [threading.Thread(target=t, daemon=True) for t in (self._read, self._detect)]
        self.seconds: list[float] = []

    def __enter__(self) -> LiveSession:
        for thread in self._threads:
            thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stopping.set()
        self._latest.close()
        for thread in self._threads:
            thread.join(timeout=5)

    def frames(self):
        """Each new frame with the objects to draw on it."""
        index = -1
        while item := self._latest.after(index):
            index, _, frame = item
            with self._lock:
                visible = self._tracker.visible(time.perf_counter(), frame.shape[1], frame.shape[0])
            yield index, frame, visible
        if self._error:
            raise self._error

    def _read(self) -> None:
        try:
            for index, frame in enumerate(self._video.frames()):
                if self._stopping.is_set():
                    break
                self._latest.put(index, time.perf_counter(), frame)
        except BaseException as error:
            self._error = error
        finally:
            self._latest.close()

    def _detect(self) -> None:
        index = -1
        try:
            while not self._stopping.is_set() and (item := self._latest.after(index)):
                index, moment, frame = item
                start = time.perf_counter()
                found = self._detector.candidates(frame, self._tracker.lowest_useful_score)
                self.seconds.append(time.perf_counter() - start)
                with self._lock:
                    self._tracker.update(found, moment)
                    visible = self._tracker.visible(moment, frame.shape[1], frame.shape[0])
                self._on_result(index, visible)
        except BaseException as error:
            self._error = error
            self._latest.close()


def watch(
    camera: int,
    config: DetectConfig,
    on_result: Callable[[int, list[Detection]], None],
    *,
    record_to: Path | None,
    max_frames: int | None,
    show: bool,
) -> tuple[VideoSource, int, float, float]:
    """Run until q, Ctrl+C or `max_frames`. Returns the source, frames shown, frames per second
    and seconds per detection."""
    video = VideoSource(camera)
    sink, shown, finished = None, 0, False
    try:
        detector = live_detector(config, video.first)
        if record_to:
            sink = VideoSink(record_to, video.fps, video.width, video.height)
        started = time.perf_counter()
        with LiveSession(video, detector, on_result) as session:
            try:
                for _, frame, objects in session.frames():
                    picture = draw(frame, objects) if show or sink else frame
                    if sink:
                        sink.write(picture)
                    shown += 1
                    if (show and _quit_pressed(picture)) or shown == max_frames:
                        break
            except KeyboardInterrupt:
                log.info("stopped")
        finished = True
        elapsed = time.perf_counter() - started
        per_detection = statistics.median(session.seconds) if session.seconds else 0.0
        return video, shown, shown / elapsed, per_detection
    finally:
        video.close()
        if sink:
            sink.close(keep=finished)
        if show:
            cv2.destroyAllWindows()


def _quit_pressed(frame: np.ndarray) -> bool:
    try:
        cv2.imshow(WINDOW, frame)
        return cv2.waitKey(1) & 0xFF == ord("q")
    except cv2.error as error:
        raise InputError("no display is available; run again with --no-window") from error
