"""Your own clips (or permissively licensed stock clips) in a plain folder.

Name each file by what it shows; the prefix decides the label::

    fall_01.mp4, fall_bathroom.mov      -> FALL (whole clip counted as fall*)
    prayer_01.mp4, floorsit_02.mp4,
    yoga_1.mp4, lying_bed_3.mp4         -> NO FALL, hard negative
    walk_1.mp4, sit_chair_2.mp4         -> NO FALL

Optional: a ``labels.csv`` next to the clips with columns
``file,start_s,end_s`` gives exact fall intervals (one row per interval);
clips listed there override the "whole clip" rule.

* Use real falls only on mattresses, and only with consent of everyone filmed.
"""

from __future__ import annotations

import csv
from pathlib import Path

from ..records import VideoRecord
from ._common import is_hard_negative, merge_segments

NAME = "custom"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
HARD_NEG_PREFIXES = ("prayer", "namaz", "floorsit", "kneel", "yoga", "lying", "lie", "sleep", "crawl", "stretch")


def _read_labels(path: Path) -> dict[str, list[list[float]]]:
    out: dict[str, list[list[float]]] = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out.setdefault(Path(row["file"]).stem, []).append([float(row["start_s"]), float(row["end_s"])])
    return out


def parse(raw: Path) -> list[VideoRecord]:
    raw = Path(raw)
    exact = _read_labels(raw / "labels.csv")
    records: list[VideoRecord] = []
    for v in sorted(p for p in raw.rglob("*") if p.suffix.lower() in VIDEO_EXTS):
        stem = v.stem.lower()
        is_fall = stem.startswith("fall") or v.stem in exact
        segs = merge_segments(exact[v.stem]) if v.stem in exact else ([[0.0, 1e6]] if is_fall else [])
        records.append(
            VideoRecord(
                dataset=NAME,
                video_id=str(v.relative_to(raw).with_suffix("")).replace(" ", "_"),
                subject=v.stem,
                source=str(v.relative_to(raw)),
                fps=None,
                has_fall=is_fall,
                fall_segments=segs,
                activity=stem.split("_")[0],
                hard_negative=(not is_fall) and (stem.startswith(HARD_NEG_PREFIXES) or is_hard_negative(stem)),
            )
        )
    return records
