"""How many people are in each test video (for the accuracy-vs-crowd table)."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

from ..vision.pose import PersonDetector


def count_people(frames_rgb: np.ndarray, detector: PersonDetector, every: int = 10, min_conf: float = 0.5) -> dict[str, float]:
    """Persons per sampled frame -> ``{"max", "p90", "median", "frames"}``; p90 ignores the odd spurious box."""
    counts = []
    for t in range(0, len(frames_rgb), max(1, every)):
        persons = detector(cv2.cvtColor(np.ascontiguousarray(frames_rgb[t]), cv2.COLOR_RGB2BGR))
        counts.append(sum(p.conf >= min_conf for p in persons))
    if not counts:
        return {"max": 0, "p90": 0, "median": 0, "frames": 0}
    c = np.asarray(counts, float)
    return {"max": int(c.max()), "p90": float(np.percentile(c, 90)), "median": float(np.median(c)), "frames": len(counts)}


def count_all(frames: Mapping[str, np.ndarray], uids, detector: PersonDetector, every: int = 10, min_conf: float = 0.5) -> dict[str, dict]:
    return {u: count_people(frames[u], detector, every, min_conf) for u in uids if u in frames}
