"""Reading and writing images and video, with validation."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from .errors import CameraError, InputError

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_IMAGE_BYTES = 100 * 1024 * 1024
FALLBACK_FPS = 25.0


def find_images(source: Path) -> list[Path]:
    """One image, or every image below a folder, in a stable order."""
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise InputError(f"'{source.name}' is not a supported image type")
        return [source]
    if not source.is_dir():
        raise InputError(f"'{source.name}' was not found")
    images = sorted(
        p
        for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith(".")
    )
    if not images:
        raise InputError(f"no images found in '{source.name}'")
    return images


def read_image(path: Path) -> np.ndarray:
    """Read an image as BGR. Camera rotation stored in EXIF is applied by OpenCV."""
    try:
        if path.stat().st_size > MAX_IMAGE_BYTES:
            raise InputError(f"'{path.name}' is larger than {MAX_IMAGE_BYTES // 2**20} MB")
        # Reading the bytes here, not in cv2.imread, also handles non-ASCII paths on Windows.
        data = np.fromfile(path, dtype=np.uint8)
    except OSError as error:
        raise InputError(f"could not read '{path.name}'") from error
    with _quiet_opencv():
        try:
            image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        except cv2.error:  # for example, more pixels than OpenCV allows
            image = None
    if image is None:
        raise InputError(f"'{path.name}' is not a readable image")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise InputError(f"could not encode '{path.name}'")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.tobytes())


class VideoSource:
    """Frames from a video file or a camera."""

    def __init__(self, source: Path | int) -> None:
        self.is_camera = isinstance(source, int)
        if isinstance(source, Path) and not source.is_file():
            raise InputError(f"'{source.name}' was not found")
        with _quiet_opencv():
            self._capture = cv2.VideoCapture(source if isinstance(source, int) else str(source))
            ok, first = self._capture.read() if self._capture.isOpened() else (False, None)
        if not ok or first is None:
            self._capture.release()
            if isinstance(source, int):
                raise CameraError(
                    f"camera {source} could not be opened. Check that it is connected and not in "
                    "use. On macOS, allow your terminal under System Settings > Privacy & Security "
                    "> Camera, then restart the terminal."
                )
            raise InputError(f"'{source.name}' is not a readable video")
        self.first = first
        self._pending: np.ndarray | None = first
        self.height, self.width = first.shape[:2]
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if np.isfinite(fps) and 1 <= fps <= 240 else FALLBACK_FPS

    def frames(self) -> Iterator[np.ndarray]:
        if self._pending is not None:
            pending, self._pending = self._pending, None
            yield pending
        while True:
            ok, frame = self._capture.read()
            if not ok:
                return
            yield frame

    def close(self) -> None:
        self._capture.release()


class VideoSink:
    """Writes an MP4. The file gets its final name only when the video is complete."""

    def __init__(self, path: Path, fps: float, width: int, height: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path, self._partial = path, path.with_name(f".partial-{path.name}")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self._partial), fourcc, fps, (width, height))
        if not self._writer.isOpened():
            raise InputError(f"could not create video '{path.name}'")

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def close(self, *, keep: bool) -> None:
        self._writer.release()
        if keep:
            self._partial.replace(self._path)
        else:
            self._partial.unlink(missing_ok=True)


@contextlib.contextmanager
def _quiet_opencv() -> Iterator[None]:
    """Silence OpenCV's own messages: they print full file paths, and errors are reported here."""
    previous = cv2.getLogLevel()
    cv2.setLogLevel(0)  # 0 is "silent"
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
    try:
        yield
    finally:
        cv2.setLogLevel(previous)
