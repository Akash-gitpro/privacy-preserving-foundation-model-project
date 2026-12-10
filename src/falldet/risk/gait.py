"""Measure gait and sit-to-stand from everyday movement in the room (no test, no wearable).

Clinicians judge fall risk with timed tests: gait speed, the Timed Up-and-Go,
the chair-rise test. The camera sees the same movements many times a day, so
it can measure them passively:

**Walking bouts.** A person upright and moving sideways across the image at
> ``walk_bh_s`` for at least ``min_walk_s`` is walking. For the bout we report

* ``speed_mps``   hip speed in body heights / s times ``person_height_m`` (1.65 m by default)
* ``cadence``     steps per minute: each crossing of the two ankles (side view) is one step
* ``step_cv``     variability of the time between steps (std / mean); steady walkers are ~0.02-0.04
* ``sway_deg``    standard deviation of the trunk angle while walking

**Sit-to-stand.** The hip-to-ankle height grows from ~0.5 (seated) to ~1
(standing) of the person's standing value. When someone has just stood up
and is stable, we look back: the rise starts when the hips last left the
seated level and ends when they first reach ``stand_ratio`` of standing.
Healthy adults rise in about 1-2 s; much longer means weak legs.

Side view works best: walking straight at the camera moves the hips very little
across the image and is not counted (better none than a wrong number).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..severity.features import PoseState
from .instability import ANKLES, HIPS, _mid

DEFAULTS = {
    "person_height_m": 1.65,
    "walk_bh_s": 0.15,  # slower than this is not walking
    "min_walk_s": 3.0,  # shortest bout that is measured
    "min_steps": 4,
    "sit_ratio": 0.65,  # hip-ankle height / standing value: below = seated
    "stand_ratio": 0.95,  # above = standing
    "max_rise_s": 8.0,
    "history_s": 12.0,
    "min_conf": 0.3,
}


@dataclass
class Measurement:
    kind: str  # walk | sit_to_stand
    t: float
    key: int
    values: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "t": round(self.t, 2), "key": self.key} | {k: round(v, 4) for k, v in self.values.items()}


@dataclass
class _Frame:
    t: float
    hip: np.ndarray | None
    ankle_dx: float | None  # left ankle x - right ankle x
    leg: float | None  # ankle y - hip y (px)
    height: float
    upright: bool
    angle: float | None


class _Track:
    def __init__(self) -> None:
        self.frames: deque[_Frame] = deque()
        self.walk_start: float | None = None
        self.last_rise_end = float("-inf")


def _walk_values(frames: list[_Frame], cfg: dict) -> dict | None:
    fr = [f for f in frames if f.hip is not None]
    if len(fr) < 5:
        return None
    bh = float(np.median([f.height for f in fr]))
    x = np.array([f.hip[0] for f in fr])
    # trim the slow start and stop (the bout is detected over a 1 s window): keep the part that moved
    i0 = int(np.argmax(np.abs(x - x[0]) > 0.05 * bh))
    i1 = len(x) - 1 - int(np.argmax(np.abs(x[::-1] - x[-1]) > 0.05 * bh))
    dur = fr[i1].t - fr[i0].t
    if i1 <= i0 or dur <= 0:
        return None
    speed = abs(float(x[i1] - x[i0])) / dur / bh
    dx = [(f.t, f.ankle_dx) for f in fr if f.ankle_dx]  # None (ankle not seen) and exact 0 carry no side
    crossings = [t1 for (_, a), (t1, b) in zip(dx[:-1], dx[1:], strict=True) if a * b < 0]
    if len(crossings) < cfg["min_steps"]:
        return None
    gaps = np.diff(crossings)
    angles = [f.angle for f in fr if f.angle is not None]
    return {
        "speed_mps": speed * cfg["person_height_m"],
        "cadence": 60.0 * (len(crossings) - 1) / max(1e-6, crossings[-1] - crossings[0]),
        "step_cv": float(np.std(gaps) / np.mean(gaps)),
        "sway_deg": float(np.std(angles)) if len(angles) > 2 else 0.0,
        "duration_s": dur,
    }


class GaitAnalyzer:
    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = DEFAULTS | (cfg or {})
        self.tracks: dict[int, _Track] = {}

    def _frame(self, s: PoseState) -> _Frame:
        mc = self.cfg["min_conf"]
        k = s.kpts
        hip = _mid(k, HIPS, mc)
        la, ra = (None if k is None or k[i, 2] < mc else k[i, :2] for i in ANKLES)
        ank = _mid(k, ANKLES, mc)
        return _Frame(s.t, hip, None if la is None or ra is None else float(la[0] - ra[0]),
                      None if hip is None or ank is None else float(ank[1] - hip[1]), s.height, s.upright, s.angle)

    def update(self, t: float, states: dict[int, PoseState]) -> list[Measurement]:
        cfg, out = self.cfg, []
        for key, s in states.items():
            tr = self.tracks.setdefault(key, _Track())
            tr.frames.append(self._frame(s))
            while tr.frames and t - tr.frames[0].t > cfg["history_s"]:
                tr.frames.popleft()
            out += self._walking(key, tr, t)
            out += self._sit_to_stand(key, tr, t)
        for k in [k for k, tr in self.tracks.items() if t - tr.frames[-1].t > 2.0]:
            del self.tracks[k]
        return out

    # ------------------------------------------------------------------ walking
    def _walking(self, key: int, tr: _Track, t: float) -> list[Measurement]:
        cfg = self.cfg
        recent = [f for f in tr.frames if t - f.t <= 1.0 and f.hip is not None]
        moving = False
        if len(recent) >= 3 and recent[-1].upright:
            v = abs(float(recent[-1].hip[0] - recent[0].hip[0])) / max(1e-6, recent[-1].t - recent[0].t)
            moving = v / float(np.median([f.height for f in recent])) >= cfg["walk_bh_s"]
        if moving:
            tr.walk_start = tr.walk_start if tr.walk_start is not None else recent[0].t
            return []
        if tr.walk_start is None:
            return []
        start, tr.walk_start = tr.walk_start, None
        bout = [f for f in tr.frames if start <= f.t <= t]
        if bout and bout[-1].t - bout[0].t >= cfg["min_walk_s"] and (v := _walk_values(bout, cfg)):
            return [Measurement("walk", t, key, v)]
        return []

    # ------------------------------------------------------------------ sit to stand
    def _sit_to_stand(self, key: int, tr: _Track, t: float) -> list[Measurement]:
        cfg = self.cfg
        # lying frames are left out: their hip-ankle height is small too, but that is not sitting
        legs = [(f.t, f.leg) for f in tr.frames if f.leg is not None and (f.angle is None or f.angle < 70)]
        last = [leg for tt, leg in legs if t - tt <= 0.5]
        if len(last) < 3 or not tr.frames[-1].upright:
            return []
        ref = float(np.median(last))
        if max(last) - min(last) > 0.05 * ref:  # still moving: not standing still yet
            return []
        legs = [(tt, leg) for tt, leg in legs if tt > tr.last_rise_end]
        below = [tt for tt, leg in legs if leg < cfg["sit_ratio"] * ref]
        if not below:
            return []
        t_low = below[-1]  # last moment still clearly seated
        t1 = next((tt for tt, leg in legs if tt > t_low and leg >= cfg["stand_ratio"] * ref), None)
        seated = min(leg for tt, leg in legs if tt <= t_low)
        t0 = max(tt for tt, leg in legs if tt <= t_low and leg <= seated + 0.05 * ref)  # start of the rise
        if t1 is None or not 0 < t1 - t0 <= cfg["max_rise_s"]:
            return []
        tr.last_rise_end = t1
        return [Measurement("sit_to_stand", t, key, {"rise_s": t1 - t0})]
