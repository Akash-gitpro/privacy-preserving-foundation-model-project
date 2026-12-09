"""GMDCSA-24: a dataset for human fall detection in videos (Alam et al., Data in Brief 2024).

Source:  https://zenodo.org/records/12921216 (CC BY 4.0), GitHub mirror by the authors.
Content: 4 subjects, 79 fall + 81 ADL clips, MP4 30 fps, mostly 1280x720,
         recorded in real homes with varied clothing.
Labels:  ``Subject N/ADL.csv`` and ``Subject N/Fall.csv`` with columns
         ``File Name, Length (seconds), Time of Recording, Attire, Description, Classes``.
         ``Classes`` lists intervals in seconds, e.g.
         ``BW[2.1 to 3.0]; Lying[3.0 to 8.0]`` or ``Standing[2.4 to 3.6; 6.6 to 7.9]``.
         Fall classes are ``BW``, ``FW``, ``SW`` (backward/forward/sideward).

Expected raw layout::

    raw/gmdcsa24/Subject 1/ADL/01.mp4
    raw/gmdcsa24/Subject 1/Fall/01.mp4
    raw/gmdcsa24/Subject 1/ADL.csv, Fall.csv
"""

from __future__ import annotations

import csv
import logging
import re
from pathlib import Path

from ..records import VideoRecord
from ._common import is_hard_negative, merge_segments

log = logging.getLogger(__name__)

NAME = "gmdcsa24"
FPS = 30.0
FALL_CLASSES = {"bw", "fw", "sw"}
POST_FALL_CLASSES = ("lying", "laying", "sleeping", "fallen")
_CLASS_RE = re.compile(r"([A-Za-z][A-Za-z _/-]*?)\s*\[([^\]]*)\]")
_INTERVAL_RE = re.compile(r"([\d.]+)\s*to\s*([\d.]+)")


def parse_classes(text: str) -> dict[str, list[list[float]]]:
    """``"BW[2 to 3]; Lying[3 to 8]"`` -> ``{"bw": [[2, 3]], "lying": [[3, 8]]}``."""
    out: dict[str, list[list[float]]] = {}
    for name, body in _CLASS_RE.findall(text):
        key = name.strip().lower()
        for a, b in _INTERVAL_RE.findall(body):
            out.setdefault(key, []).append([float(a), float(b)])
    return out


def fall_segments_from_classes(classes: dict[str, list[list[float]]], max_gap: float = 1.0) -> list[list[float]]:
    """Fall intervals, extended with lying intervals that start right after a fall."""
    falls = [seg for k, v in classes.items() if k in FALL_CLASSES for seg in v]
    if not falls:
        return []
    segs = merge_segments(falls)
    lying = sorted(seg for k, v in classes.items() if any(w in k for w in POST_FALL_CLASSES) for seg in v)
    for ly in lying:
        if any(0 <= ly[0] - f[1] <= max_gap for f in segs):
            segs.append(ly)
    return merge_segments(segs, gap=max_gap)


def _read_csv(path: Path) -> dict[str, str]:
    """``{file_name: classes_string}``."""
    out: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8-sig", errors="ignore") as f:
        for row in csv.DictReader(f):
            row = {k.strip().lower(): (v or "") for k, v in row.items() if k}
            name = row.get("file name") or row.get("filename") or ""
            if name:
                out[Path(name.strip()).stem] = row.get("classes", "")
    return out


def parse(raw: Path) -> list[VideoRecord]:
    raw = Path(raw)
    records: list[VideoRecord] = []
    for subj_dir in sorted(p for p in raw.rglob("Subject*") if p.is_dir()):
        for kind in ("ADL", "Fall"):
            vid_dir, csv_path = subj_dir / kind, subj_dir / f"{kind}.csv"
            if not vid_dir.is_dir():
                continue
            labels = _read_csv(csv_path) if csv_path.exists() else {}
            for v in sorted(vid_dir.glob("*.mp4")):
                classes = parse_classes(labels.get(v.stem, ""))
                segs = fall_segments_from_classes(classes) if kind == "Fall" else []
                if kind == "Fall" and not segs:
                    log.warning("gmdcsa24: no fall interval for %s; skipped", v)
                    continue
                activity = ", ".join(sorted(classes)) or kind.lower()
                records.append(
                    VideoRecord(
                        dataset=NAME,
                        video_id=f"{subj_dir.name}/{kind}/{v.stem}".replace(" ", "_"),
                        subject=subj_dir.name.replace(" ", "_"),
                        source=str(v.relative_to(raw)),
                        fps=FPS,
                        has_fall=kind == "Fall",
                        fall_segments=segs,
                        activity=activity,
                        hard_negative=kind == "ADL" and is_hard_negative(activity),
                    )
                )
    return records
