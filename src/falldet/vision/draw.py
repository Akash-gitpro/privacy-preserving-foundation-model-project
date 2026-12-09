"""Overlays for the live demo window (drawn on the privacy-filtered frame only)."""

from __future__ import annotations

import cv2
import numpy as np

from .pose import Person


def _color(track_id: int) -> tuple[int, int, int]:
    rng = np.random.RandomState(abs(track_id) * 7919 + 1)
    return tuple(int(c) for c in rng.randint(80, 255, 3))


def draw_persons(frame: np.ndarray, persons: list[Person], zones: dict[int, str] | None = None) -> np.ndarray:
    """Box + ``ID n | zone`` label per person (in place)."""
    for p in persons:
        c = _color(p.track_id)
        x1, y1, x2, y2 = (int(v) for v in p.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        label = f"ID {p.track_id}" if p.track_id >= 0 else "person"
        if zones and p.track_id in zones:
            label += f" | {zones[p.track_id]}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), c, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    return frame


def draw_status(frame: np.ndarray, text: str, fps: float | None = None) -> np.ndarray:
    """Top-left status bar (privacy mode, people count, FPS)."""
    msg = text + (f" | {fps:4.1f} FPS" if fps else "")
    cv2.rectangle(frame, (0, 0), (min(frame.shape[1], 12 + 9 * len(msg)), 26), (0, 0, 0), -1)
    cv2.putText(frame, msg, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame
