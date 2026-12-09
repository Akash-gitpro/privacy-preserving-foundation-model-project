"""YOLO-pose keypoint sequences for every cached video (input of the pose baseline).

Keypoints are extracted from the **same** cached frames as the video models
(same fps and length), so a clip window ``[start, start + window)`` means the
same moment for the teacher, the student and the pose model.

One person per video: the most confident, largest person in the first frame
where someone is seen, then whoever is closest to the previous position (the
fall datasets show one actor; live multi-person tracking is handled by
ByteTrack in the demo instead).

Saved per video as ``(T, 17, 3)`` float32: ``x / width, y / height, confidence``;
frames with nobody are all zeros.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np

from ..vision.pose import Person, PersonDetector

log = logging.getLogger(__name__)


def select_person(persons: list[Person], prev_center: np.ndarray | None) -> Person | None:
    """Continue the previous person if any, else take the most prominent one."""
    persons = [p for p in persons if p.keypoints is not None]
    if not persons:
        return None
    centers = [(p.box[:2] + p.box[2:]) / 2 for p in persons]
    if prev_center is not None:
        return persons[int(np.argmin([np.linalg.norm(c - prev_center) for c in centers]))]
    areas = [float((p.box[2] - p.box[0]) * (p.box[3] - p.box[1])) * p.conf for p in persons]
    return persons[int(np.argmax(areas))]


def extract_keypoints(frames_rgb: np.ndarray, detector: PersonDetector) -> np.ndarray:
    """``(T, H, W, 3)`` RGB frames -> ``(T, 17, 3)`` normalised keypoints of the main person."""
    T, H, W = frames_rgb.shape[:3]
    out = np.zeros((T, 17, 3), np.float32)
    prev = None
    for t in range(T):
        p = select_person(detector(cv2.cvtColor(np.ascontiguousarray(frames_rgb[t]), cv2.COLOR_RGB2BGR)), prev)
        if p is None:
            continue
        prev = (p.box[:2] + p.box[2:]) / 2
        k = p.keypoints.astype(np.float32)
        out[t, :, 0] = k[:, 0] / W
        out[t, :, 1] = k[:, 1] / H
        out[t, :, 2] = k[:, 2]
    return out


def keypoint_path(cache_dir: str | Path, uid: str, tag: str) -> Path:
    return Path(cache_dir) / tag / f"{uid}.npy"


def build_keypoint_cache(
    frames: Mapping[str, np.ndarray], cache_dir: str | Path, detector: PersonDetector, tag: str
) -> dict[str, np.ndarray]:
    """Extract (or load already extracted) keypoints for every video in ``frames``."""
    out: dict[str, np.ndarray] = {}
    todo = [u for u in frames if not keypoint_path(cache_dir, u, tag).exists()]
    if todo:
        log.info("extracting keypoints for %d of %d videos (cached ones are skipped)", len(todo), len(frames))
    for uid, arr in frames.items():
        path = keypoint_path(cache_dir, uid, tag)
        if not path.exists():
            if hasattr(detector, "reset"):
                detector.reset()
            k = extract_keypoints(np.asarray(arr), detector)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, k)
            tmp.rename(path)
        out[uid] = np.load(path)
    return out
