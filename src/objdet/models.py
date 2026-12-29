"""Pretrained model registry: where each file comes from and what it must hash to."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .errors import ModelError

log = logging.getLogger(__name__)

_RELEASE = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"


@dataclass(frozen=True)
class RemoteFile:
    filename: str
    sha256: str
    megabytes: float

    @property
    def url(self) -> str:
        return _RELEASE + self.filename


# Hashes were computed from the official release files on 2026-12-29.
ONNX_MODELS = {
    "yolox-nano": RemoteFile(
        "yolox_nano.onnx", "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d", 3.7
    ),
    "yolox-tiny": RemoteFile(
        "yolox_tiny.onnx", "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7", 20.2
    ),
    "yolox-s": RemoteFile(
        "yolox_s.onnx", "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063", 35.9
    ),
}
# Starting points for fine-tuning.
CHECKPOINTS = {
    "yolox-nano": RemoteFile(
        "yolox_nano.pth", "cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b", 7.7
    ),
    "yolox-tiny": RemoteFile(
        "yolox_tiny.pth", "9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0", 40.8
    ),
}


def weights_dir() -> Path:
    """`weights/` in the current folder, or the folder named by OBJDET_WEIGHTS_DIR."""
    return Path(os.environ.get("OBJDET_WEIGHTS_DIR", "weights"))


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(remote: RemoteFile, directory: Path | None = None) -> Path:
    """Return a verified local copy, downloading it if needed.

    The hash is checked every time, before anything parses the file, because a model file from an
    untrusted source is untrusted code in the case of PyTorch checkpoints.
    """
    directory = directory or weights_dir()
    target = directory / remote.filename
    if target.is_file():
        if sha256_of(target) == remote.sha256:
            return target
        raise ModelError(
            f"{remote.filename} exists but does not match the official file. "
            "It may be an incomplete download. Delete it and run the command again."
        )
    directory.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s (%.1f MB)", remote.filename, remote.megabytes)
    handle, temporary = tempfile.mkstemp(dir=directory, suffix=".part")
    partial = Path(temporary)
    try:
        with (
            os.fdopen(handle, "wb") as out,
            urllib.request.urlopen(remote.url, timeout=60) as response,  # noqa: S310 - fixed https URL
        ):
            while chunk := response.read(1 << 20):
                out.write(chunk)
        if sha256_of(partial) != remote.sha256:
            raise ModelError(f"the download of {remote.filename} is corrupt; nothing was saved")
        partial.replace(target)  # atomic: a half-written file never gets the final name
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        reason = getattr(error, "reason", error)
        raise ModelError(
            f"could not download {remote.filename} ({reason}). Check your connection, or download "
            f"it by hand from {remote.url} into the weights folder."
        ) from error
    finally:
        partial.unlink(missing_ok=True)
    return target


def resolve(model: str, directory: Path | None = None) -> Path:
    """Turn a registry name or a path to an .onnx file into a local file."""
    if model in ONNX_MODELS:
        return fetch(ONNX_MODELS[model], directory)
    path = Path(model).expanduser()
    if path.suffix.lower() != ".onnx":
        raise ModelError(
            f"unknown model '{path.name}'. Use one of {', '.join(ONNX_MODELS)}, or a path to an .onnx file."
        )
    if not path.is_file():
        raise ModelError(f"model file '{path.name}' was not found")
    return path
