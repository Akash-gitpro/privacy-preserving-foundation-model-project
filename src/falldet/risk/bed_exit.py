"""Bed-exit alert: warn staff when a resident sits up or gets out of bed, mainly at night.

Many falls in hospitals and care homes happen when a frail person gets out of
bed alone at night (to the toilet, confused, half asleep). Pressure mats under
the mattress do this today; here the camera and the bed zone from
``scripts/mark_zones.py`` do it.

The state is kept **per bed zone**, not per track id: trackers often change a
person's id when they sit up or stand, and the question is about the bed anyway.

    empty ──(someone lying in the bed zone for confirm_s)──► occupied
    occupied ──(person in the bed zone, upright, confirm_s)──► sitting up   -> warning "sitting up in bed" (low)
    occupied / sitting up ──(bed zone empty for confirm_s and someone up outside it,
                             or empty for empty_s)──► exited               -> alert "left the bed" (medium, high at night)
    exited ──(someone lying in the bed zone again)──► occupied              (back in bed, no alert)

``active_hours`` limits the alerts to the night (default 21:00-07:00); outside
those hours the states are still followed but nothing is sent. Use ``"always"``
for high-risk patients.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from ..vision.pose import Person
from ..vision.posture import is_upright
from ..vision.zones import ZoneMap
from .events import BED_EXIT, BED_SIT_UP, RiskEvent

EMPTY, OCCUPIED, SITTING, EXITED = "empty", "occupied", "sitting_up", "exited"

DEFAULTS = {
    "confirm_s": 2.0,  # a state must hold this long (keypoint noise, someone reaching over the bed)
    "empty_s": 60.0,  # bed empty but nobody seen walking away: wait this long (a blanket can hide a sleeper)
    "active_hours": "21:00-07:00",  # "always" | "never" | "HH:MM-HH:MM" (may wrap past midnight)
    "warn_sit_up": True,  # early warning when they sit up, before standing
}


def in_hours(spec: str, now: dt.datetime) -> bool:
    if spec == "always":
        return True
    if spec == "never":
        return False
    a, b = (dt.time.fromisoformat(x.strip()) for x in spec.split("-"))
    t = now.time()
    return a <= t < b if a < b else (t >= a or t < b)


@dataclass
class _Bed:
    name: str
    state: str = EMPTY
    candidate: str | None = None
    candidate_since: float = 0.0
    someone_up_outside: bool = False


class BedExitMonitor:
    def __init__(self, zones: ZoneMap, cfg: dict | None = None) -> None:
        self.cfg = DEFAULTS | (cfg or {})
        self.zones = [z for z in zones.zones if z.kind == "bed"]
        self.beds = {z.name: _Bed(z.name) for z in self.zones}

    @staticmethod
    def _observed(zone, persons: list[Person], w: int, h: int) -> tuple[str, bool]:
        """What the camera sees in this bed right now (empty / lying / upright), and whether someone is up outside it."""
        inside = [zone.contains(p.anchor / [w, h]) for p in persons]
        up_outside = any(is_upright(p) and not i for p, i in zip(persons, inside, strict=True))
        if not any(inside):
            return EMPTY, up_outside
        return (SITTING if any(is_upright(p) for p, i in zip(persons, inside, strict=True) if i) else OCCUPIED), up_outside

    def update(self, t: float, persons: list[Person], width: int, height: int, now: dt.datetime | None = None) -> list[RiskEvent]:
        now = now or dt.datetime.now()
        active = in_hours(self.cfg["active_hours"], now)
        events = []
        for z in self.zones:
            bed = self.beds[z.name]
            seen, up_outside = self._observed(z, persons, width, height)
            target = self._next(bed.state, seen)
            if target is None:
                bed.candidate = None
                continue
            if bed.candidate != target:
                bed.candidate, bed.candidate_since, bed.someone_up_outside = target, t, False
            bed.someone_up_outside |= up_outside
            wait = self.cfg["confirm_s"] if target != EXITED or bed.someone_up_outside else self.cfg["empty_s"]
            if t - bed.candidate_since < wait:
                continue
            prev, bed.state, bed.candidate = bed.state, target, None
            if not active:
                continue
            if target == SITTING and self.cfg["warn_sit_up"]:
                events.append(RiskEvent(BED_SIT_UP, -1, t, "low", "sitting up in bed (may get out)", {"bed": z.name}))
            elif target == EXITED:
                night = self.cfg["active_hours"] != "always"
                events.append(RiskEvent(BED_EXIT, -1, t, "high" if night else "medium",
                                        "left the bed" + (" at night" if night else ""), {"bed": z.name, "from": prev}))
        return events

    @staticmethod
    def _next(state: str, seen: str) -> str | None:
        """State the bed moves to if ``seen`` lasts ``confirm_s``; None = stay."""
        if seen == OCCUPIED:
            return OCCUPIED if state != OCCUPIED else None
        if seen == SITTING:
            return SITTING if state == OCCUPIED else None  # someone upright in an empty bed zone = staff / visitor
        if state in (OCCUPIED, SITTING):
            return EXITED
        return None
