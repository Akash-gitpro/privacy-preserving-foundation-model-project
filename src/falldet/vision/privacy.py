"""Privacy filters applied **before** a frame is shown, stored, sent in an alert or fed to the fall model.

Modes (choose per camera / per ward policy):

``none``           raw video (only for development).
``blur_face``      faces blurred; face region from the 5 face keypoints, falling
                   back to the top of the person box when keypoints are missing.
``blur_person``    the whole body of every person is pixelated (shape and motion kept).
``skeleton``       black canvas with only the pose skeleton drawn; no pixels of
                   the person or room survive. Strongest privacy.

Fail-safe: with ``fail_safe=True`` (default for ``blur_*`` modes), a frame in
which the detector found nobody is pixelated as a whole, so a missed detection
never leaks an unblurred face.

Because these are plain ``frame -> frame`` functions, the same filter is used
to build privacy-filtered training caches (see ``scripts/prepare_dataset.py
--privacy``), so the fall model is trained and evaluated on exactly what the
deployed system sees.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cv2
import numpy as np

from .pose import FACE_KPTS, SKELETON_EDGES, Person, PersonDetector

PRIVACY_MODES = ("none", "blur_face", "blur_person", "skeleton")

# A distinct colour per limb group keeps skeletons readable for both humans and the model.
_LIMB_COLORS = {
    "head": (255, 200, 0), "arm": (0, 200, 255), "torso": (0, 255, 120), "leg": (255, 80, 200),
}


def _edge_color(a: int, b: int) -> tuple[int, int, int]:
    if a <= 4 and b <= 4:
        return _LIMB_COLORS["head"]
    if {a, b} <= {5, 6, 11, 12}:
        return _LIMB_COLORS["torso"]
    if max(a, b) <= 10:
        return _LIMB_COLORS["arm"]
    return _LIMB_COLORS["leg"]


def _clip_box(box: Sequence[float], w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def pixelate(region: np.ndarray, blocks: int = 8) -> np.ndarray:
    """Irreversible mosaic (stronger than Gaussian blur, which can be partly undone)."""
    h, w = region.shape[:2]
    if h == 0 or w == 0:
        return region
    small = cv2.resize(region, (max(1, w * blocks // max(w, h)), max(1, h * blocks // max(w, h))), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def face_box(p: Person, frame_shape: tuple[int, ...], scale: float = 1.8, min_conf: float = 0.3) -> tuple[int, int, int, int]:
    """Box around the face keypoints (expanded), or the top 22% of the body box."""
    h, w = frame_shape[:2]
    pts = [p.kpt(i, min_conf) for i in FACE_KPTS]
    pts = [q for q in pts if q is not None]
    x1, y1, x2, y2 = p.box
    if len(pts) >= 2:
        pts_a = np.array(pts)
        cx, cy = pts_a.mean(0)
        size = max(np.ptp(pts_a[:, 0]), np.ptp(pts_a[:, 1]), 0.12 * (x2 - x1), 12.0) * scale
        return _clip_box((cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2), w, h)
    head_h = 0.22 * (y2 - y1)
    return _clip_box((x1, y1, x2, y1 + head_h), w, h)


def draw_skeleton(canvas: np.ndarray, p: Person, thickness: int = 3, min_conf: float = 0.3) -> np.ndarray:
    """Draw one person's skeleton (in place) and return the canvas."""
    if p.keypoints is None:
        x1, y1, x2, y2 = (int(v) for v in p.box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (200, 200, 200), thickness)  # no pose -> show the box only
        return canvas
    for a, b in SKELETON_EDGES:
        pa, pb = p.kpt(a, min_conf), p.kpt(b, min_conf)
        if pa is not None and pb is not None:
            cv2.line(canvas, tuple(int(v) for v in pa), tuple(int(v) for v in pb), _edge_color(a, b), thickness, cv2.LINE_AA)
    for i in range(len(p.keypoints)):
        q = p.kpt(i, min_conf)
        if q is not None:
            cv2.circle(canvas, tuple(int(v) for v in q), thickness + 1, (255, 255, 255), -1, cv2.LINE_AA)
    return canvas


def apply_privacy(frame: np.ndarray, persons: list[Person], mode: str = "blur_face", fail_safe: bool = True) -> np.ndarray:
    """Return a privacy-filtered **copy** of ``frame`` (BGR)."""
    if mode not in PRIVACY_MODES:
        raise ValueError(f"privacy mode must be one of {PRIVACY_MODES}, got {mode!r}")
    if mode == "none":
        return frame.copy()
    h, w = frame.shape[:2]
    if mode == "skeleton":
        canvas = np.zeros_like(frame)
        for p in persons:
            draw_skeleton(canvas, p, thickness=max(2, round(min(h, w) / 160)))
        return canvas
    out = frame.copy()
    if not persons and fail_safe:
        return pixelate(out, blocks=16)
    for p in persons:
        box = face_box(p, frame.shape) if mode == "blur_face" else _clip_box(p.box, w, h)
        x1, y1, x2, y2 = box
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = pixelate(out[y1:y2, x1:x2], blocks=6 if mode == "blur_face" else 10)
    return out


def make_frame_filter(detector: PersonDetector, mode: str, fail_safe: bool = True) -> Callable[[np.ndarray], np.ndarray]:
    """``frame -> privacy frame`` closure, used to build privacy-filtered dataset caches."""

    def _filter(frame: np.ndarray) -> np.ndarray:
        return apply_privacy(frame, detector(frame), mode, fail_safe)

    return _filter
