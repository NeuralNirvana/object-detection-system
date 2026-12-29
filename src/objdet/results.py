"""JSON and CSV output. Only file names relative to the input are written, never absolute paths."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .types import Detection

CSV_COLUMNS = ("source", "frame", "track", "label", "class_id", "score", "x1", "y1", "x2", "y2")


def _csv_safe(text: str) -> str:
    """Stop spreadsheets from running a file name such as `=cmd()` as a formula."""
    return "'" + text if text.startswith(("=", "+", "-", "@", "\t", "\r")) else text


def write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Iterable[tuple[str, int | None, Detection]]) -> None:
    """One row per detection. `frame` is empty for still images."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for source, frame, d in rows:
            position = ["" if v is None else v for v in (frame, d.track_id)]
            box = d.as_dict()["box"].values()
            writer.writerow(
                [_csv_safe(source), *position, _csv_safe(d.label), d.class_id, round(d.score, 4), *box]
            )
