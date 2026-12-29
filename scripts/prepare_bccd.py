"""Download the BCCD blood-cell dataset (MIT licence) and convert it to COCO format.

Usage: python scripts/prepare_bccd.py [--out data/bccd]

The download is pinned to one commit and its contents are checked against a known hash. The
official train, validation and test splits are kept, except that a training or
validation image that is byte-identical to a test image is dropped, so no test image is trained on.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree

COMMIT = "d272fb14cdff6e473fafeeeba32aba5f560e9e43"
URL = f"https://codeload.github.com/Shenggan/BCCD_Dataset/zip/{COMMIT}"
CONTENT_SHA256 = "9358971741c3024a99b84f230651fabb7f0d28dad10b752e0732c9798b99391a"
CLASSES = ("RBC", "WBC", "Platelets")
SPLITS = ("test", "val", "train")  # test first: earlier splits win when an image repeats


def content_hash(files: dict[str, bytes]) -> str:
    """Hash names and contents. A zip's own hash can change when GitHub re-creates the archive."""
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode() + b"\0" + hashlib.sha256(files[name]).digest())
    return digest.hexdigest()


def download() -> dict[str, bytes]:
    with urllib.request.urlopen(URL, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    pattern = re.compile(r"[^/]+/BCCD/((?:Annotations|JPEGImages|ImageSets/Main)/[\w.]+)")
    files = {m[1]: archive.read(n) for n in archive.namelist() if (m := pattern.fullmatch(n))}
    if content_hash(files) != CONTENT_SHA256:
        raise SystemExit("error: the download does not match the expected dataset")
    return files


def convert(files: dict[str, bytes], out: Path) -> dict[str, dict[str, int]]:
    seen: set[str] = set()
    counts = {}
    for split in SPLITS:
        images, annotations, skipped = [], [], 0
        (out / split).mkdir(parents=True, exist_ok=True)
        for stem in files[f"ImageSets/Main/{split}.txt"].decode().split():
            data = files[f"JPEGImages/{stem}.jpg"]
            if (digest := hashlib.sha256(data).hexdigest()) in seen:
                skipped += 1
                continue
            seen.add(digest)
            root = ElementTree.fromstring(files[f"Annotations/{stem}.xml"])  # noqa: S314 - hash-verified
            image_id = len(images) + 1
            size = {k: int(root.findtext(f"size/{k}") or 0) for k in ("width", "height")}
            images.append({"id": image_id, "file_name": f"{stem}.jpg", **size})
            (out / split / f"{stem}.jpg").write_bytes(data)
            for item in root.iter("object"):
                x1, y1, x2, y2 = (
                    float(item.findtext(f"bndbox/{k}") or 0) for k in ("xmin", "ymin", "xmax", "ymax")
                )
                if x2 <= x1 or y2 <= y1:
                    continue  # a few labels in the source have no area
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": CLASSES.index(item.findtext("name") or "") + 1,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "area": (x2 - x1) * (y2 - y1),
                        "iscrowd": 0,
                    }
                )
        document = {
            "info": {"source": URL, "license": "MIT, Copyright (c) 2017 shenggan"},
            "images": images,
            "annotations": annotations,
            "categories": [{"id": i, "name": n} for i, n in enumerate(CLASSES, start=1)],
        }
        (out / f"{split}.json").write_text(json.dumps(document) + "\n", encoding="utf-8")
        counts[split] = {
            "images": len(images),
            "objects": len(annotations),
            "duplicates_skipped": skipped,
        }
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download BCCD and convert it to COCO format.")
    parser.add_argument("--out", type=Path, default=Path("data/bccd"))
    target = parser.parse_args().out
    print(json.dumps(convert(download(), target), indent=2))
