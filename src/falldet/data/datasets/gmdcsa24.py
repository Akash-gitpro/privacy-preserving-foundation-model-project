"""GMDCSA-24: a dataset for human fall detection in videos (Alam et al., Data in Brief 2024).

Source:  https://zenodo.org/records/12921216 (CC BY 4.0), GitHub mirror by the authors.
Content: 4 subjects, 79 fall + 81 ADL clips, MP4 30 fps, mostly 1280x720,
         recorded in real homes with varied clothing.
Labels:  ``Subject N/ADL.csv`` and ``Subject N/Fall.csv`` with columns
         ``File Name, Length (seconds), Time of Recording, Attire, Description, Classes``.
         ``Classes`` lists intervals in seconds, e.g.
         ``Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]`` (the real files),
         ``BW[2.1 to 3.0]`` or ``Standing[2.4 to 3.6; 6.6 to 7.9]``.
         Fall classes name ``BW``, ``FW`` or ``SW`` (backward/forward/sideward),
         as ``Falling (SW)``, ``Fall (FW)`` or bare ``SW``; one row has a missing ``)``.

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

# The Zenodo zip has old CSVs without fall times; the authors' v2 CSVs are bundled here (CC BY 4.0).
BUNDLED_LABELS = Path(__file__).with_name("gmdcsa24_labels")

NAME = "gmdcsa24"
FPS = 30.0
FALL_CLASSES = {"bw", "fw", "sw", "fall"}
POST_FALL_CLASSES = ("lying", "laying", "sleeping", "fallen")
_CLASS_RE = re.compile(r"([^;\[\]]+?)\s*\[([^\]]*)\]")
_FALL_RE = re.compile(r"\b(fall|falling|bw|fw|sw)\b")
_INTERVAL_RE = re.compile(r"([\d.]+)\s*(?:to|-)?\s*([\d.]+)")   # one row writes "[2.3 6]"


def parse_classes(text: str) -> dict[str, list[list[float]]]:
    """``"Falling (SW)[2 to 3]; Lying[3 to 8]"`` -> ``{"sw": [[2, 3]], "lying": [[3, 8]]}``.

    Fall classes are keyed by their direction (``bw``/``fw``/``sw``), or ``fall`` when none is given.
    """
    out: dict[str, list[list[float]]] = {}
    for name, body in _CLASS_RE.findall(text):
        key = name.strip().strip(",").strip().lower()
        if _FALL_RE.search(key):
            direction = re.search(r"\b(bw|fw|sw)\b", key)
            key = direction.group(1) if direction else "fall"
        for a, b in _INTERVAL_RE.findall(body):
            out.setdefault(key, []).append([float(a), float(b)])
    return out


def untimed_fall(text: str, length: float, classes: dict[str, list[list[float]]]) -> list[list[float]]:
    """A fall named without an interval (``"Falling (FW); Sitting[0 to 1.7]"``): it runs from the end
    of the other activities to the end of the clip."""
    named = [p.strip().lower() for p in text.split(";") if "[" not in p]
    if length <= 0 or not any(_FALL_RE.search(n) for n in named):
        return []
    start = max((seg[1] for v in classes.values() for seg in v), default=0.0)
    return [[start, length]] if start < length else []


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


def _read_csv(path: Path) -> dict[str, tuple[str, float]]:
    """``{file_name: (classes_string, length_seconds)}``."""
    out: dict[str, tuple[str, float]] = {}
    with open(path, newline="", encoding="utf-8-sig", errors="ignore") as f:
        for row in csv.DictReader(f):
            row = {k.strip().lower(): (v or "") for k, v in row.items() if k}
            name = row.get("file name") or row.get("filename") or ""
            if name:
                try:
                    length = float(row.get("length (seconds)", "") or 0)
                except ValueError:
                    length = 0.0
                out[Path(name.strip()).stem] = (row.get("classes", ""), length)
    return out


def _labels(subj_dir: Path, kind: str) -> dict[str, tuple[str, float]]:
    """The subject's own CSV if it has fall times (a ``Classes`` column), else the bundled v2 copy."""
    own = subj_dir / f"{kind}.csv"
    labels = _read_csv(own) if own.exists() else {}
    if any(text.strip() for text, _ in labels.values()):
        return labels
    num = re.search(r"\d+", subj_dir.name)
    bundled = BUNDLED_LABELS / f"Subject_{num.group(0) if num else ''}_{kind}.csv"
    if bundled.exists():
        log.info("gmdcsa24: %s has no fall times; using bundled %s", own, bundled.name)
        return _read_csv(bundled)
    return labels


def parse(raw: Path) -> list[VideoRecord]:
    raw = Path(raw)
    records: list[VideoRecord] = []
    for subj_dir in sorted(p for p in raw.rglob("Subject*") if p.is_dir()):
        for kind in ("ADL", "Fall"):
            vid_dir = subj_dir / kind
            if not vid_dir.is_dir():
                continue
            labels = _labels(subj_dir, kind)
            for v in sorted(vid_dir.glob("*.mp4")):
                text, length = labels.get(v.stem, ("", 0.0))
                classes = parse_classes(text)
                segs = []
                if kind == "Fall":
                    segs = fall_segments_from_classes(classes) or untimed_fall(text, length, classes)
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
