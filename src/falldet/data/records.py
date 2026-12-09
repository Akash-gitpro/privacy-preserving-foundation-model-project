"""A single, dataset-independent description of one labelled video.

Every dataset parser (UR-Fall, Le2i, UP-Fall, CAUCAFall, GMDCSA-24, hard
negatives) converts its own annotation format into a list of
:class:`VideoRecord`. Everything downstream (frame caching, clip windows,
splits, training, evaluation) only ever sees ``VideoRecord`` objects, which is
what makes cross-dataset evaluation a one-liner.

Indexes are stored as JSON-lines files (one record per line) so they are easy
to diff, grep and inspect.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class VideoRecord:
    """One video (or one image sequence) with its fall annotation.

    Attributes:
        dataset: short dataset name, e.g. ``"urfall"``.
        video_id: unique id inside the dataset, e.g. ``"fall-01"``.
        subject: actor / participant id. Splits are made by subject (or by
            video when subjects are unknown) so the same person never appears
            in both train and test.
        source: path to a video file, a folder of frames, or a zip of frames,
            relative to the dataset's raw root (or absolute).
        fps: native frame rate of ``source``. Required for frame folders.
        has_fall: video-level label (True if any fall happens in the video).
        fall_segments: list of ``[start_s, end_s]`` intervals (seconds) where
            the person is falling *or lying on the floor after the fall*.
            Empty for non-fall videos.
        activity: free-text activity name (``"walking"``, ``"lying on bed"``...).
        hard_negative: True for "looks like a fall but isn't" activities
            (lying down on purpose, sitting/kneeling on the floor, prayer,
            yoga...). Used for the lying != fall evaluation.
        view: camera / view id when a dataset has several cameras.
        extra: anything dataset-specific worth keeping.
    """

    dataset: str
    video_id: str
    subject: str
    source: str
    fps: float | None = None
    has_fall: bool = False
    fall_segments: list[list[float]] = field(default_factory=list)
    activity: str = ""
    hard_negative: bool = False
    view: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def uid(self) -> str:
        """Globally unique id ``dataset/video_id``."""
        return f"{self.dataset}/{self.video_id}"

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "VideoRecord":
        return cls(**d)


def save_index(records: list[VideoRecord], path: str | Path) -> Path:
    """Write records to a JSON-lines index file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.to_json() + "\n")
    return path


def load_index(path: str | Path) -> list[VideoRecord]:
    """Read records from a JSON-lines index file."""
    with open(path, encoding="utf-8") as f:
        return [VideoRecord.from_dict(json.loads(line)) for line in f if line.strip()]


def summarize(records: list[VideoRecord]) -> dict[str, int]:
    """Counts used by the prepare scripts to print a quick sanity summary."""
    return {
        "videos": len(records),
        "falls": sum(r.has_fall for r in records),
        "non_falls": sum(not r.has_fall for r in records),
        "hard_negatives": sum(r.hard_negative for r in records),
        "subjects": len({r.subject for r in records}),
    }
