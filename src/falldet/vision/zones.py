"""Room zones (bed, floor, chair, door, bathroom...) drawn once per camera.

Zones are polygons stored in **normalised** coordinates (0..1), so the same
file works whether the camera streams 640x480 or 1920x1080. They are used
later for context-aware rules, e.g. *lying in the bed zone = normal*,
*lying in the floor zone = possible fall*, *leaving the bed zone at night =
bed-exit alert*.

File format (``configs/zones/<camera>.json``)::

    {"camera": "room1", "zones": [
        {"name": "bed_1", "kind": "bed", "polygon": [[0.1, 0.5], [0.45, 0.5], [0.45, 0.9], [0.1, 0.9]]}
    ]}
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .pose import Person

ZONE_KINDS = ("bed", "floor", "chair", "door", "bathroom", "other")
ZONE_COLORS = {
    "bed": (255, 160, 60), "floor": (60, 60, 230), "chair": (60, 200, 60),
    "door": (0, 200, 230), "bathroom": (200, 60, 200), "other": (160, 160, 160),
}


@dataclass
class Zone:
    name: str
    kind: str
    polygon: list[list[float]]  # normalised [x, y] points, at least 3

    def __post_init__(self) -> None:
        if self.kind not in ZONE_KINDS:
            raise ValueError(f"zone kind must be one of {ZONE_KINDS}, got {self.kind!r}")
        if len(self.polygon) < 3:
            raise ValueError(f"zone {self.name!r} needs at least 3 points")

    def pixels(self, width: int, height: int) -> np.ndarray:
        """Polygon in pixel coordinates, ``int32 (N, 2)`` as OpenCV expects."""
        return (np.asarray(self.polygon, dtype=np.float32) * [width, height]).round().astype(np.int32)

    def contains(self, xy_norm: tuple[float, float] | np.ndarray) -> bool:
        """Is a normalised point inside (or on the edge of) the polygon?"""
        poly = np.asarray(self.polygon, dtype=np.float32)
        return cv2.pointPolygonTest(poly, (float(xy_norm[0]), float(xy_norm[1])), False) >= 0


@dataclass
class ZoneMap:
    camera: str = "camera"
    zones: list[Zone] = field(default_factory=list)

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: str | Path) -> ZoneMap:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d.get("camera", Path(path).stem), [Zone(**z) for z in d.get("zones", [])])

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"camera": self.camera, "zones": [asdict(z) for z in self.zones]}, indent=2), encoding="utf-8")
        return path

    # ------------------------------------------------------------------ queries
    def zones_at(self, xy_px: np.ndarray, width: int, height: int) -> list[Zone]:
        """All zones containing a pixel point."""
        p = np.asarray(xy_px, dtype=np.float32) / [width, height]
        return [z for z in self.zones if z.contains(p)]

    def zone_of(self, person: Person, width: int, height: int) -> str:
        """Kind of the zone the person's anchor (mid-hip / feet) is in.

        Priority when zones overlap: bed > chair > bathroom > door > floor > other.
        Returns ``"none"`` if the person is outside every zone.
        """
        kinds = {z.kind for z in self.zones_at(person.anchor, width, height)}
        for k in ("bed", "chair", "bathroom", "door", "floor", "other"):
            if k in kinds:
                return k
        return "none"

    def draw(self, frame: np.ndarray, alpha: float = 0.25) -> np.ndarray:
        """Overlay the zones (in place) and return the frame."""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        for z in self.zones:
            pts = z.pixels(w, h)
            cv2.fillPoly(overlay, [pts], ZONE_COLORS[z.kind])
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)
        for z in self.zones:
            pts = z.pixels(w, h)
            cv2.polylines(frame, [pts], True, ZONE_COLORS[z.kind], 2, cv2.LINE_AA)
            x, y = pts.min(0)
            cv2.putText(frame, z.name, (int(x) + 4, int(y) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ZONE_COLORS[z.kind], 2, cv2.LINE_AA)
        return frame


class ZoneEditor:
    """State machine behind the click-to-draw zone tool (GUI-independent, so it is unit-tested)."""

    def __init__(self, width: int, height: int, camera: str = "camera", zone_map: ZoneMap | None = None) -> None:
        self.w, self.h = width, height
        self.map = zone_map or ZoneMap(camera)
        self.kind = "bed"
        self.points: list[list[float]] = []  # current, unfinished polygon (normalised)

    def add_point(self, x_px: int, y_px: int) -> None:
        self.points.append([round(x_px / self.w, 4), round(y_px / self.h, 4)])

    def close_zone(self) -> Zone | None:
        """Finish the current polygon; ignored if it has fewer than 3 points."""
        if len(self.points) < 3:
            return None
        n = sum(z.kind == self.kind for z in self.map.zones) + 1
        zone = Zone(f"{self.kind}_{n}", self.kind, self.points)
        self.map.zones.append(zone)
        self.points = []
        return zone

    def undo(self) -> None:
        """Remove the last point, or the last finished zone if no point is pending."""
        if self.points:
            self.points.pop()
        elif self.map.zones:
            self.map.zones.pop()

    def render(self, frame: np.ndarray) -> np.ndarray:
        out = self.map.draw(frame.copy())
        if self.points:
            pts = (np.asarray(self.points) * [self.w, self.h]).astype(np.int32)
            cv2.polylines(out, [pts], False, ZONE_COLORS[self.kind], 2, cv2.LINE_AA)
            for p in pts:
                cv2.circle(out, tuple(int(v) for v in p), 4, ZONE_COLORS[self.kind], -1)
        help_txt = f"kind={self.kind} | b bed  f floor  c chair  d door  t bathroom  o other | ENTER close  u undo  s save  q quit"
        cv2.putText(out, help_txt, (8, self.h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return out
