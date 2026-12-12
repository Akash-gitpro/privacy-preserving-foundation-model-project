"""UP-Fall Detection Dataset (Universidad Panamericana).

Source:  https://sites.google.com/up.edu.mx/har-up/ (Google Drive links on the page)
Content: 17 subjects x 11 activities x 3 trials, two cameras (Camera1 lateral,
         Camera2 frontal) at ~18 fps, images inside one zip per trial/camera,
         e.g. ``Subject1Activity1Trial1Camera1.zip``.
Activities (ids from the paper, Martínez-Villaseñor et al., Sensors 2019):
         1 falling forward using hands, 2 falling forward using knees,
         3 falling backwards, 4 falling sideward, 5 falling sitting in empty chair,
         6 walking, 7 standing, 8 sitting, 9 picking up an object, 10 jumping,
         11 laying, (20 = on knees after a fall).
Labels:  per-sample ``Tag`` column in the sensor CSVs. If a per-trial CSV with
         ``Timestamp`` and ``Tag`` columns is found next to the zip
         (``Subject1Activity1Trial1.csv``), frame-level fall segments are taken
         from rows whose tag is 1-5 or 20. Otherwise the whole fall trial is
         treated as a fall video (falls last ~10 s, so this is a coarse label).
Licence: research use; cite the Sensors 2019 paper. Check the website terms.
"""

from __future__ import annotations

import csv
import logging
import re
from datetime import datetime
from pathlib import Path

from ..records import VideoRecord
from ._common import merge_segments

log = logging.getLogger(__name__)

NAME = "upfall"
DEFAULT_FPS = 18.0
FALL_IDS = {1, 2, 3, 4, 5}
ACTIVITIES = {
    1: "fall forward hands", 2: "fall forward knees", 3: "fall backwards", 4: "fall sideward",
    5: "fall sitting empty chair", 6: "walking", 7: "standing", 8: "sitting", 9: "picking up object",
    10: "jumping", 11: "laying",
}
PATTERN = re.compile(r"Subject(\d+)Activity(\d+)Trial(\d+)Camera(\d+)", re.I)


def _parse_ts(text: str) -> float | None:
    """UP-Fall timestamps look like ``2018-07-04T12:04:17.366473`` (``_`` instead of ``:`` in file names)."""
    text = text.strip().replace("_", ":")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    return None


def _tag_segments(csv_path: Path) -> list[list[float]] | None:
    """Fall segments (seconds from trial start) from a per-trial CSV, or ``None`` if unusable."""
    try:
        with open(csv_path, newline="", errors="ignore", encoding="utf-8") as f:
            rows = list(csv.reader(f))
    except OSError:
        return None
    header_i = next((i for i, r in enumerate(rows[:3]) if any(c.strip().lower() == "tag" for c in r)), None)
    if header_i is None:
        return None
    header = [c.strip().lower() for c in rows[header_i]]
    t_col, tag_col = header.index("timestamp") if "timestamp" in header else 0, header.index("tag")
    samples = []
    for r in rows[header_i + 1 :]:
        if len(r) <= tag_col:
            continue
        t = _parse_ts(r[t_col])
        try:
            tag = int(float(r[tag_col]))
        except ValueError:
            continue
        if t is not None:
            samples.append((t, tag))
    if not samples:
        return None
    t0 = samples[0][0]
    segs = []
    for (t, tag), nxt in zip(samples, samples[1:] + [samples[-1]], strict=True):
        if tag in FALL_IDS or tag == 20:
            segs.append([round(t - t0, 4), round(max(nxt[0], t) - t0 + 1e-3, 4)])
    return merge_segments(segs, gap=0.2)


def parse(raw: Path) -> list[VideoRecord]:
    raw = Path(raw)
    records: list[VideoRecord] = []
    sources = [p for p in raw.rglob("*") if PATTERN.search(p.name) and (p.suffix.lower() == ".zip" or p.is_dir())]
    for src in sorted(sources):
        m = PATTERN.search(src.name)
        subj, act, trial, cam = (int(x) for x in m.groups())
        if act not in ACTIVITIES:
            continue
        is_fall = act in FALL_IDS
        segs: list[list[float]] = []
        if is_fall:
            csv_path = next(iter(src.parent.glob(f"Subject{subj}Activity{act}Trial{trial}*.csv")), None)
            segs = (_tag_segments(csv_path) if csv_path else None) or [[0.0, 1e6]]  # whole trial
        records.append(
            VideoRecord(
                dataset=NAME,
                video_id=f"S{subj:02d}A{act:02d}T{trial}C{cam}",
                subject=f"S{subj:02d}",
                source=str(src.relative_to(raw)),
                fps=DEFAULT_FPS,
                has_fall=is_fall,
                fall_segments=segs,
                activity=ACTIVITIES[act],
                hard_negative=act in {8, 11},  # sitting, laying
                view=f"cam{cam}",
                extra={"coarse_label": bool(segs == [[0.0, 1e6]])},
            )
        )
    return records
