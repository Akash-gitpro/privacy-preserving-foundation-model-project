"""Per-person crops and per-track clip buffers.

With several people in a room, the fall model is run on **each tracked
person's crop** rather than the whole frame, so one person's fall is not
diluted by others walking around. ``TrackBuffers`` keeps the last ``length``
crops for each track id and forgets tracks that disappeared.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np


def square_box(box: np.ndarray, pad: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Square box around ``box`` (+``pad`` fraction), clipped to the image."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    nx1, ny1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    nx2, ny2 = int(round(cx + side / 2)), int(round(cy + side / 2))
    return max(0, nx1), max(0, ny1), min(width, nx2), min(height, ny2)


def crop_person(frame: np.ndarray, box: np.ndarray, size: int = 224, pad: float = 0.15) -> np.ndarray:
    """Square, padded crop resized to ``size x size``. Out-of-frame parts are black."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = square_box(box, pad, w, h)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((size, size, 3), dtype=frame.dtype)
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    canvas = np.zeros((side, side, 3), dtype=frame.dtype)
    oy, ox = (side - ch) // 2, (side - cw) // 2
    canvas[oy : oy + ch, ox : ox + cw] = crop
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


class TrackBuffers:
    """Rolling buffer of the last ``length`` crops for each track id."""

    def __init__(self, length: int = 32, max_missing: int = 30) -> None:
        self.length, self.max_missing = length, max_missing
        self.buffers: dict[int, deque[np.ndarray]] = {}
        self.last_seen: dict[int, int] = {}
        self.frame_idx = 0

    def update(self, crops: dict[int, np.ndarray]) -> None:
        """Add this frame's crops and drop tracks not seen for ``max_missing`` frames."""
        self.frame_idx += 1
        for tid, crop in crops.items():
            self.buffers.setdefault(tid, deque(maxlen=self.length)).append(crop)
            self.last_seen[tid] = self.frame_idx
        for tid in [t for t, s in self.last_seen.items() if self.frame_idx - s > self.max_missing]:
            self.buffers.pop(tid, None)
            self.last_seen.pop(tid, None)

    def ready(self) -> list[int]:
        """Track ids whose buffer holds a full window."""
        return [t for t, b in self.buffers.items() if len(b) == self.length]

    def clip(self, track_id: int) -> np.ndarray:
        """``(length, H, W, 3)`` array of the buffered crops (oldest first)."""
        return np.stack(self.buffers[track_id])
