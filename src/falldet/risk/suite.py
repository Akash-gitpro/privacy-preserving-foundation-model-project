"""Everything of step 6 behind one call per frame, as used by ``scripts/demo_live.py``."""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

from ..severity.features import PoseState
from ..vision.pose import Person
from ..vision.zones import ZoneMap
from .bed_exit import BedExitMonitor
from .events import UNSTEADY, RiskEvent
from .gait import GaitAnalyzer, Measurement
from .instability import InstabilityDetector
from .score import RiskStore


class RiskSuite:
    """Pre-fall warning + bed-exit alert + passive gait / chair-rise measurements for one camera.

    ``single_person_only``: gait and chair rises are only measured when one
    person is in view, so a nurse walking through does not count as the resident.
    """

    def __init__(self, cfg: dict | None = None, zones: ZoneMap | None = None, store_dir: str | Path = "runs/risk",
                 camera: str | None = None) -> None:
        cfg = cfg or {}
        self.cfg = cfg
        self.unsteady = InstabilityDetector(cfg.get("instability"))
        has_bed = zones is not None and any(z.kind == "bed" for z in zones.zones)
        self.bed = BedExitMonitor(zones, cfg.get("bed_exit")) if has_bed else None
        self.gait = GaitAnalyzer(cfg.get("gait"))
        self.single = cfg.get("single_person_only", True)
        self.store = RiskStore(Path(store_dir) / f"{camera or (zones.camera if zones else 'camera')}.jsonl")
        self.recent_unsteady: dict[int, float] = {}  # track -> time of last warning (for drawing)

    def update(self, t: float, persons: list[Person], width: int, height: int,
               now: dt.datetime | None = None) -> tuple[list[RiskEvent], list[Measurement]]:
        states = {p.track_id: PoseState.from_person(p, t) for p in persons if p.track_id >= 0}
        events = self.unsteady.update(t, states)
        for e in events:
            self.recent_unsteady[e.key] = t
            self.store.add({"kind": "warning", "type": UNSTEADY, "t": round(t, 2)})
        if self.bed is not None:
            events += self.bed.update(t, persons, width, height, now)
        measurements = self.gait.update(t, states) if (len(states) == 1 or not self.single) else []
        if len(states) != 1 and self.single:
            self.gait.tracks.clear()  # a bout with a second person in it is not measured
        for m in measurements:
            self.store.add(m.to_dict())
        return events, measurements

    def record_fall(self, event: dict) -> None:
        self.store.add({"kind": "fall", "t": event.get("t"), "priority": event.get("priority")})

    def unsteady_tracks(self, t: float, show_s: float = 3.0) -> set[int]:
        return {k for k, tt in self.recent_unsteady.items() if t - tt <= show_s}

    def score(self) -> dict:
        return self.store.score(self.cfg.get("days", 7.0), self.cfg.get("weights"), time.time())
