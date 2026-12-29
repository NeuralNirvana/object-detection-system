"""The result type shared by every stage after inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Detection:
    """One detected object. The box is in pixels of the original image."""

    label: str
    class_id: int
    score: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int | None = None

    def as_dict(self) -> dict[str, Any]:
        track = {} if self.track_id is None else {"track": self.track_id}
        return track | {
            "label": self.label,
            "class_id": self.class_id,
            "score": round(self.score, 4),
            "box": {k: round(getattr(self, k), 1) for k in ("x1", "y1", "x2", "y2")},
        }
