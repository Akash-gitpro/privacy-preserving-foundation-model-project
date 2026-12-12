"""Le2i Fall Detection Dataset (ImViA, Université de Bourgogne).

Source:  https://imvia.ube.fr/?p=346 (official page; mirrors exist on Kaggle).
Content: ~190 videos (25 fps, 320x240) in four scenes: Coffee_room, Home,
         Lecture_room, Office. Falls and ADLs (walking, sitting, lying on a sofa...).
Labels:  one ``Annotation_files/<video name>.txt`` per video. Line 1 = first
         frame of the fall, line 2 = last frame of the fall (both 1-indexed,
         ``0`` when there is no fall), followed by per-frame bounding boxes.
         Some scenes (Lecture_room, Office) ship without annotation files in
         several mirrors; those videos are skipped and counted in the log.
Licence: research use, cite Charfi et al. (2013). Check the download page.

Expected raw layout (nesting depth may differ between mirrors; the parser
searches recursively)::

    raw/le2i/Coffee_room_01/Videos/video (1).avi
    raw/le2i/Coffee_room_01/Annotation_files/video (1).txt
"""

from __future__ import annotations

import logging
from pathlib import Path

from ..records import VideoRecord
from ._common import natural_key

log = logging.getLogger(__name__)

NAME = "le2i"
FPS = 25.0
# After the annotated fall ends the person is usually lying on the floor. We
# extend the positive segment by this many seconds so "fallen" frames count
# as fall, matching the UR-Fall convention. Set to 0 to use the raw labels.
POST_FALL_S = 1.0


def read_annotation(txt: Path) -> tuple[int, int] | None:
    """Return ``(start_frame, end_frame)`` (1-indexed) or ``None`` if no fall."""
    lines = [ln.strip() for ln in txt.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if len(lines) < 2 or not (lines[0].isdigit() and lines[1].isdigit()):
        # Some files start directly with bounding boxes (comma separated) -> no fall
        return None
    s, e = int(lines[0]), int(lines[1])
    if s <= 0 or e <= 0 or e < s:
        return None
    return s, e


def _scene_of(video: Path, raw: Path) -> str:
    """Scene name = first path component under the raw root, e.g. ``Coffee_room_01``."""
    rel = video.relative_to(raw).parts
    return rel[0] if len(rel) > 1 else "unknown"


def parse(raw: Path) -> list[VideoRecord]:
    raw = Path(raw)
    videos = sorted((p for p in raw.rglob("*") if p.suffix.lower() in {".avi", ".mp4"}), key=lambda p: natural_key(str(p)))
    records: list[VideoRecord] = []
    skipped = 0
    for v in videos:
        ann = None
        for folder in ("Annotation_files", "Annotations_files", "annotation_files"):
            cand = v.parent.parent / folder / f"{v.stem}.txt"
            if cand.exists():
                ann = cand
                break
        if ann is None:
            skipped += 1
            continue
        fall = read_annotation(ann)
        scene = _scene_of(v, raw)
        segs = [[round((fall[0] - 1) / FPS, 4), round(fall[1] / FPS + POST_FALL_S, 4)]] if fall else []
        records.append(
            VideoRecord(
                dataset=NAME,
                video_id=f"{scene}/{v.stem}".replace(" ", "_"),
                subject=scene,  # no actor ids; scene is the safest grouping
                source=str(v.relative_to(raw)),
                fps=FPS,
                has_fall=fall is not None,
                fall_segments=segs,
                activity="fall" if fall else "adl",
                hard_negative=False,  # Le2i does not label ADL types; lying-on-sofa clips exist but are unlabelled
                view=scene,
            )
        )
    if skipped:
        log.info("le2i: %d videos without annotation files skipped", skipped)
    return records
