"""Live status of one camera for the dashboard, written by ``scripts/demo_live.py`` about once a second.

``runs/status/<camera>.json``  people in view, fps, privacy mode, open alarm, latest banner
``runs/status/<camera>.jpg``   the latest **privacy-filtered** frame (what the demo window shows)

Files are written to a temporary name and swapped in, so the dashboard never
reads half a file. On Windows the swap can fail while the dashboard is reading;
that frame is simply skipped.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np


class StatusWriter:
    def __init__(self, camera: str, room: str | None = None, out_dir: str | Path = "runs/status",
                 every_s: float = 1.0, jpeg_quality: int = 70, max_width: int = 640) -> None:
        self.camera, self.room = camera, room or camera
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.every_s, self.quality, self.max_width = every_s, jpeg_quality, max_width
        self._last = 0.0

    def _swap(self, tmp: Path, final: Path) -> None:
        try:
            os.replace(tmp, final)
        except PermissionError:  # Windows: the dashboard has the file open right now
            tmp.unlink(missing_ok=True)

    def update(self, frame: np.ndarray | None, fps: float, people: int, privacy: str, alarm: str = "",
               warning: str = "", wall: float | None = None, force: bool = False) -> bool:
        """Write the status if ``every_s`` has passed (or ``force``). Returns True when written."""
        wall = wall if wall is not None else time.time()
        if not force and wall - self._last < self.every_s:
            return False
        self._last = wall
        if frame is not None:
            h, w = frame.shape[:2]
            if w > self.max_width:
                frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)))
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                tmp = self.dir / f"{self.camera}.jpg.tmp"
                tmp.write_bytes(buf.tobytes())
                self._swap(tmp, self.dir / f"{self.camera}.jpg")
        state = {"camera": self.camera, "room": self.room, "wall": round(wall, 2),
                 "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(wall)), "fps": round(fps, 1),
                 "people": int(people), "privacy": privacy, "alarm": alarm, "warning": warning,
                 "has_image": frame is not None}
        tmp = self.dir / f"{self.camera}.json.tmp"
        tmp.write_text(json.dumps(state), encoding="utf-8")
        self._swap(tmp, self.dir / f"{self.camera}.json")
        return True
