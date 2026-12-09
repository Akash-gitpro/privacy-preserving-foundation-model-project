"""One call per frame: detect + track people, apply privacy, assign zones, buffer per-person crops.

Privacy guarantee: the raw frame is used **only** for pose estimation inside
``process``. Everything returned (display frame, crops for the fall model,
images for alerts) comes from the privacy-filtered frame.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .crops import TrackBuffers, crop_person
from .draw import draw_persons, draw_status
from .pose import Person, PersonDetector
from .privacy import apply_privacy
from .zones import ZoneMap


@dataclass
class FrameResult:
    persons: list[Person]
    privacy_frame: np.ndarray  # BGR, safe to show / store / send
    zones: dict[int, str] = field(default_factory=dict)  # track_id -> zone kind
    ready_tracks: list[int] = field(default_factory=list)  # tracks with a full clip buffered
    latency_ms: float = 0.0

    def annotated(self, privacy: str, fps: float | None = None, zone_map: ZoneMap | None = None) -> np.ndarray:
        """Copy of the privacy frame with zones, boxes and a status bar drawn on it."""
        out = self.privacy_frame.copy()
        if zone_map is not None:
            zone_map.draw(out)
        draw_persons(out, self.persons, self.zones)
        return draw_status(out, f"privacy={privacy} | people={len(self.persons)}", fps)


class VisionPipeline:
    def __init__(
        self,
        detector: PersonDetector,
        privacy: str = "blur_face",
        zones: ZoneMap | None = None,
        clip_len: int = 32,
        crop_size: int = 224,
        fail_safe: bool = True,
    ) -> None:
        self.detector, self.privacy, self.zone_map = detector, privacy, zones
        self.crop_size, self.fail_safe = crop_size, fail_safe
        self.buffers = TrackBuffers(length=clip_len)

    def process(self, frame_bgr: np.ndarray) -> FrameResult:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        persons = self.detector(frame_bgr)
        safe = apply_privacy(frame_bgr, persons, self.privacy, self.fail_safe)
        del frame_bgr  # nothing below may touch raw pixels
        zones = {p.track_id: self.zone_map.zone_of(p, w, h) for p in persons} if self.zone_map else {}
        crops = {p.track_id: crop_person(safe, p.box, self.crop_size) for p in persons if p.track_id >= 0}
        self.buffers.update(crops)
        return FrameResult(persons, safe, zones, self.buffers.ready(), (time.perf_counter() - t0) * 1000)
