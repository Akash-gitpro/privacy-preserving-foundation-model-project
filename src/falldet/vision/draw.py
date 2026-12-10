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


def draw_fall_scores(frame: np.ndarray, persons: list[Person], scores: dict[int, float], alarms: set[int],
                     uncertainty: dict[int, float] | None = None) -> np.ndarray:
    """Fall probability (+/- MC-dropout spread) under each tracked person; red box when in alarm (in place).

    Key ``-1`` is a whole-frame (scene) score, written under the status bar.
    """
    unc = uncertainty or {}

    def txt(k: int) -> str:
        return f"p={scores[k]:.2f}" + (f"+/-{unc[k]:.2f}" if unc.get(k) else "")

    if -1 in scores:
        c = (0, 0, 255) if -1 in alarms else (0, 200, 0)
        cv2.putText(frame, f"scene fall {txt(-1)}", (6, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
    for p in persons:
        if p.track_id not in scores:
            continue
        x1, y1, x2, y2 = (int(v) for v in p.box)
        alarm = p.track_id in alarms
        c = (0, 0, 255) if alarm else (0, 200, 0)
        if alarm:
            cv2.rectangle(frame, (x1, y1), (x2, y2), c, 4)
        label = f"{'FALL ' if alarm else ''}{txt(p.track_id)}"
        cv2.putText(frame, label, (x1 + 3, min(frame.shape[0] - 5, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
    return frame


SEVERITY_COLORS = {"green": (0, 170, 0), "amber": (0, 150, 255), "red": (0, 0, 255)}


def draw_severity(frame: np.ndarray, persons: list[Person], results: dict) -> np.ndarray:
    """``SEV 72 RED`` tag above each fallen person being followed (``results``: track id -> SeverityResult)."""
    for p in persons:
        r = results.get(p.track_id)
        if r is None:
            continue
        x1, y1 = int(p.box[0]), int(p.box[1])
        label = f"SEV {r.score} {r.band.upper()}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y = max(th + 34, y1 - 30)
        cv2.rectangle(frame, (x1, y - th - 6), (x1 + tw + 8, y + 4), SEVERITY_COLORS[r.band], -1)
        cv2.putText(frame, label, (x1 + 4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


BANNER_COLORS = {"red": (0, 0, 255), "amber": (0, 150, 255), "green": (0, 150, 0)}


def draw_alarm_banner(frame: np.ndarray, text: str, color: str = "red", row: int = 0) -> np.ndarray:
    """Banner along the bottom edge (in place): red = alert, amber = checking / warning, green = cancelled.

    ``row=1`` draws it just above the bottom one (fall prevention warnings, step 6).
    """
    h, w = frame.shape[:2]
    y = h - 34 * row
    cv2.rectangle(frame, (0, y - 34), (w, y), BANNER_COLORS[color], -1)
    cv2.putText(frame, text, (10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def draw_unsteady(frame: np.ndarray, persons: list[Person], tracks: set[int]) -> np.ndarray:
    """Amber ``UNSTEADY`` box around people who just lost their balance (in place)."""
    for p in persons:
        if p.track_id in tracks:
            x1, y1, x2, y2 = (int(v) for v in p.box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), BANNER_COLORS["amber"], 3)
            cv2.putText(frame, "UNSTEADY", (x1 + 3, min(frame.shape[0] - 5, y2 + 40)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        BANNER_COLORS["amber"], 2, cv2.LINE_AA)
    return frame
