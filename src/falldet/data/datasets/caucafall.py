"""CAUCAFall (Universidad del Cauca) — falls in an uncontrolled home environment.

Source:  https://data.mendeley.com/datasets/7w7fccy7ky (CC BY 4.0)
Content: 10 subjects x 10 activities (5 falls: forward, backward, left,
         right, from sitting; 5 ADLs: walking, hopping, picking up an object,
         sitting, kneeling). Each activity folder holds an ``.avi`` video, the
         ``.png`` frames and one YOLO-style ``.txt`` label per frame
         (``class cx cy w h``). ``classes.txt`` names the classes
         (``fall`` / ``nofall``). 23 fps.
Paper:   Eraso et al., "Dataset CAUCAFall", Data in Brief 2022.

Expected raw layout::

    raw/caucafall/Subject.1/Fall backwards/<video>.avi
    raw/caucafall/Subject.1/Fall backwards/<frame>.png + <frame>.txt
    raw/caucafall/.../classes.txt
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..records import VideoRecord
from ._common import is_hard_negative, natural_key, runs_to_segments

log = logging.getLogger(__name__)

NAME = "caucafall"
FPS = 23.0


def _fall_class_id(folder: Path, raw: Path) -> int:
    """Read ``classes.txt`` (nearest one up the tree) to find which id means 'fall'."""
    for d in [folder, *folder.parents]:
        f = d / "classes.txt"
        if f.exists():
            names = [ln.strip().lower() for ln in f.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            for i, n in enumerate(names):
                if n.replace("-", "").replace("_", "") == "fall":
                    return i
        if d == raw:
            break
    return 1  # documented default: 0 = nofall, 1 = fall


def _frame_labels(folder: Path, fall_id: int) -> np.ndarray:
    txts = sorted((p for p in folder.glob("*.txt") if p.name.lower() != "classes.txt"), key=lambda p: natural_key(p.name))
    lab = []
    for t in txts:
        first = t.read_text(encoding="utf-8", errors="ignore").split()
        lab.append(bool(first) and first[0].isdigit() and int(first[0]) == fall_id)
    return np.array(lab, dtype=bool)


def parse(raw: Path) -> list[VideoRecord]:
    raw = Path(raw)
    records: list[VideoRecord] = []
    activity_dirs = sorted({p.parent for p in raw.rglob("*.txt") if p.name.lower() != "classes.txt"}, key=lambda p: natural_key(str(p)))
    for folder in activity_dirs:
        rel = folder.relative_to(raw).parts
        subject = next((p for p in rel if p.lower().startswith("subject")), rel[0] if rel else "unknown")
        activity = folder.name
        videos = sorted(folder.glob("*.avi")) + sorted(folder.glob("*.mp4"))
        src = videos[0] if videos else folder  # prefer the video, fall back to the png frames
        lab = _frame_labels(folder, _fall_class_id(folder, raw))
        is_fall = activity.lower().startswith("fall") or bool(lab.any())
        segs = runs_to_segments(lab, FPS) if lab.any() else []
        if is_fall and not segs:
            log.warning("caucafall: %s looks like a fall but has no fall frames; kept as non-fall", folder)
            is_fall = False
        records.append(
            VideoRecord(
                dataset=NAME,
                video_id=f"{subject}/{activity}".replace(" ", "_"),
                subject=subject,
                source=str(src.relative_to(raw)),
                fps=FPS,
                has_fall=is_fall,
                fall_segments=segs,
                activity=activity,
                hard_negative=(not is_fall) and (is_hard_negative(activity) or "sit" in activity.lower()),
            )
        )
    return records
