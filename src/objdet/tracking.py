"""Follows objects between frames, so that labels stay put and boxes move smoothly."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .types import Detection

MATCH_IOU = 0.3
FORGET_AFTER = 0.5  # seconds without a match
MEMORY = 0.6  # seconds over which class evidence fades
SWITCH_MARGIN = 1.3  # how much stronger a new label must be to replace the current one
MAX_PREDICTION = 0.12


@dataclass(frozen=True)
class Candidate:
    """One box with its score for every class, before a label is chosen."""

    box: np.ndarray
    scores: np.ndarray


class SmoothBox:
    """One Euro filter on centre and size: steady when still, quick when moving."""

    def __init__(self, box: np.ndarray, time: float) -> None:
        self._value, self._speed, self._time = _to_center(box), np.zeros(4), time

    def update(self, box: np.ndarray, time: float) -> None:
        step = max(time - self._time, 1e-3)
        target = _to_center(box)
        self._speed += _blend(1.0, step) * ((target - self._value) / step - self._speed)
        # Speed is measured in box sizes per second, so near and far objects are treated alike.
        relative = np.abs(self._speed) / max(float(self._value[2:].max()), 1.0)
        for i in range(4):
            self._value[i] += _blend(0.8 + 8.0 * max(0.0, relative[i] - 0.15), step) * (
                target[i] - self._value[i]
            )
        self._time = time

    def at(self, time: float) -> np.ndarray:
        """The box now, moved on by the time that detection took."""
        center = self._value.copy()
        size = max(float(center[2:].max()), 1.0)
        if np.hypot(*self._speed[:2]) > 0.25 * size:
            center[:2] += self._speed[:2] * min(max(time - self._time, 0.0), MAX_PREDICTION)
        return np.concatenate((center[:2] - center[2:] / 2, center[:2] + center[2:] / 2))


class Track:
    def __init__(self, track_id: int, candidate: Candidate, time: float) -> None:
        self.id, self.first_seen, self.last_seen = track_id, time, time
        self.box = SmoothBox(candidate.box, time)
        self._evidence = candidate.scores.astype(np.float64)
        self.class_id = int(candidate.scores.argmax())

    def update(self, candidate: Candidate, time: float) -> None:
        weight = 1 - math.exp(-(time - self.last_seen) / MEMORY)
        self._evidence += weight * (candidate.scores - self._evidence)
        best = int(self._evidence.argmax())
        if self._evidence[best] > SWITCH_MARGIN * self._evidence[self.class_id]:
            self.class_id = best
        self.box.update(candidate.box, time)
        self.last_seen = time

    @property
    def score(self) -> float:
        return float(self._evidence[self.class_id])


class Tracker:
    """Matches boxes by position only, because the label is the part that is unreliable."""

    def __init__(self, class_names: Sequence[str], score_threshold: float, confirm_after: float) -> None:
        self._names, self._threshold, self._confirm_after = class_names, score_threshold, confirm_after
        self._tracks: list[Track] = []
        self._next_id = 1

    @property
    def lowest_useful_score(self) -> float:
        """A weak box may continue a known object, but not start a new one."""
        return 0.6 * self._threshold

    def update(self, candidates: Sequence[Candidate], time: float) -> None:
        pairs = sorted(
            (
                (overlap, t, c)
                for t, track in enumerate(self._tracks)
                for c, candidate in enumerate(candidates)
                if (overlap := _iou(track.box.at(time), candidate.box)) >= MATCH_IOU
            ),
            reverse=True,
        )
        tracked, used = set(), set()
        for _, t, c in pairs:
            if t not in tracked and c not in used:
                self._tracks[t].update(candidates[c], time)
                tracked.add(t)
                used.add(c)
        self._tracks = [t for t in self._tracks if time - t.last_seen <= FORGET_AFTER]
        for c, candidate in enumerate(candidates):
            if c not in used and candidate.scores.max() >= self._threshold:
                self._tracks.append(Track(self._next_id, candidate, time))
                self._next_id += 1

    def visible(self, time: float, width: int, height: int) -> list[Detection]:
        """Confirmed objects at this moment, best score first."""
        shown = []
        for track in self._tracks:
            if (
                track.last_seen - track.first_seen < self._confirm_after
                or track.score < 0.75 * self._threshold
            ):
                continue
            box = np.clip(track.box.at(time), 0, [width, height, width, height])
            if box[2] - box[0] >= 1 and box[3] - box[1] >= 1:
                name = self._names[track.class_id]
                shown.append(
                    Detection(name, track.class_id, track.score, *map(float, box), track_id=track.id)
                )
        return sorted(shown, key=lambda d: -d.score)


def _blend(cutoff: float, step: float) -> float:
    return 1 - math.exp(-2 * math.pi * cutoff * step)


def _to_center(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = (float(v) for v in box)
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return float(overlap / union)
