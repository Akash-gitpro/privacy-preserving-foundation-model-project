"""Shared fixtures: tiny synthetic videos and fake detectors (no network, no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from falldet.vision.pose import Person


def write_video(path: Path, n_frames: int = 40, size: tuple[int, int] = (64, 48), fps: float = 30.0, moving: bool = True) -> Path:
    """A small MJPG .avi with a moving white square (works without extra codecs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for i in range(n_frames):
        f = np.zeros((h, w, 3), np.uint8)
        x = (i * 2) % (w - 10) if moving else 5
        f[10:20, x : x + 10] = 255
        vw.write(f)
    vw.release()
    return path


def make_person(track_id: int = 1, box=(20, 10, 60, 110), with_kpts: bool = True) -> Person:
    x1, y1, x2, y2 = box
    kpts = None
    if with_kpts:
        cx = (x1 + x2) / 2
        kpts = np.zeros((17, 3), np.float32)
        kpts[:, 2] = 0.9
        kpts[0, :2] = (cx, y1 + 8)          # nose
        kpts[1, :2] = (cx - 4, y1 + 5)      # eyes
        kpts[2, :2] = (cx + 4, y1 + 5)
        kpts[3, :2] = (cx - 8, y1 + 7)      # ears
        kpts[4, :2] = (cx + 8, y1 + 7)
        kpts[5, :2], kpts[6, :2] = (x1 + 5, y1 + 25), (x2 - 5, y1 + 25)  # shoulders
        kpts[7, :2], kpts[8, :2] = (x1 + 2, y1 + 45), (x2 - 2, y1 + 45)
        kpts[9, :2], kpts[10, :2] = (x1, y1 + 60), (x2, y1 + 60)
        kpts[11, :2], kpts[12, :2] = (cx - 6, y1 + 60), (cx + 6, y1 + 60)  # hips
        kpts[13, :2], kpts[14, :2] = (cx - 6, y1 + 80), (cx + 6, y1 + 80)
        kpts[15, :2], kpts[16, :2] = (cx - 6, y2 - 2), (cx + 6, y2 - 2)
    return Person(track_id, np.array(box, np.float32), 0.9, kpts)


class FakeDetector:
    """Returns the same people every frame (or nobody)."""

    def __init__(self, persons: list[Person] | None = None):
        self.persons = persons or []
        self.calls = 0

    def __call__(self, frame):
        self.calls += 1
        return self.persons


@pytest.fixture
def fake_person() -> Person:
    return make_person()
