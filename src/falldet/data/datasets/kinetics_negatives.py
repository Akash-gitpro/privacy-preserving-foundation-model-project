"""Hard negatives from Kinetics-700-2020: actions that *look* like falls but are not.

Why: elderly users pray on the floor, do yoga or stretching, sit or sleep on
the floor. A fall detector trained only on UR-Fall-style ADLs has never seen
these and raises false alarms. We add public clips of these actions as extra
NO-FALL training/evaluation data.

Classes: chosen from the official Kinetics-700-2020 class list (all names
below were checked against ``kinetics700_2020/train.csv``). Kinetics has **no
prayer class**; prayer / namaz / floor-sitting clips must come from the
``custom`` folder loader (your own or permissively-licensed stock clips).

Licence: Kinetics annotations are CC BY 4.0 (DeepMind). The *videos* are
YouTube videos owned by their uploaders; download them only for research,
respect YouTube's terms, and never redistribute them. Some videos are no
longer available — that is normal.

Expected raw layout (what ``scripts/download_kinetics_negatives.py`` writes)::

    raw/kinetics_neg/annotations/train.csv, validate.csv
    raw/kinetics_neg/clips/<class_name>/<youtube_id>_<start:06d>_<end:06d>.mp4
"""

from __future__ import annotations

import csv
from pathlib import Path

from ..records import VideoRecord

NAME = "kinetics_neg"
ANNOTATIONS_URL = "https://storage.googleapis.com/deepmind-media/Datasets/kinetics700_2020.tar.gz"

HARD_NEGATIVE_CLASSES: tuple[str, ...] = (
    "yoga",
    "situp",
    "push up",
    "stretching leg",
    "squat",
    "sleeping",
    "tai chi",
    "bending back",
    "mountain climber (exercise)",
    "exercising with an exercise ball",
    "mopping floor",
    "sweeping floor",
)


def clip_filename(youtube_id: str, start: int, end: int) -> str:
    return f"{youtube_id}_{int(start):06d}_{int(end):06d}.mp4"


def read_annotations(csv_path: Path, classes: tuple[str, ...] = HARD_NEGATIVE_CLASSES) -> list[dict]:
    """Rows of the Kinetics CSV whose label is in ``classes``."""
    wanted = set(classes)
    with open(csv_path, newline="", encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row["label"] in wanted]


def parse(raw: Path) -> list[VideoRecord]:
    """Records for every clip that was actually downloaded (missing clips are ignored)."""
    raw = Path(raw)
    records: list[VideoRecord] = []
    for class_dir in sorted(p for p in (raw / "clips").glob("*") if p.is_dir()):
        for clip in sorted(class_dir.glob("*.mp4")):
            yt_id = clip.stem.rsplit("_", 2)[0]
            records.append(
                VideoRecord(
                    dataset=NAME,
                    video_id=f"{class_dir.name}/{clip.stem}",
                    # Different YouTube videos = different people; group by video id.
                    subject=yt_id,
                    source=str(clip.relative_to(raw)),
                    fps=None,  # read from the file
                    has_fall=False,
                    activity=class_dir.name,
                    hard_negative=True,
                )
            )
    return records
