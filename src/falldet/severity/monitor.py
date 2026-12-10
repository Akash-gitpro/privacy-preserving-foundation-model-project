"""Live severity: follows each fallen person and keeps their 0-100 score up to date.

Per frame, :meth:`SeverityMonitor.observe` stores a tiny pose summary of every
tracked person (no pixels). When a fall alarm starts, :meth:`start` measures
the fall itself from the last ``pre_s`` seconds of that person's history
(drop speed, drop height, head speed), and keeps measuring for ``post_s`` more
seconds in case the alarm fired before the person reached the floor. From then on :meth:`step` updates what
happened after the fall: lying or not, moving or not, time down, failed
attempts to get up, and the voice answer (:meth:`set_voice`).

The score is recomputed at every step, so it **rises while the person stays
down**: a fall that was amber at 20 s can turn red at 3 minutes. :meth:`step`
returns a :class:`SeverityChange` whenever a case moves to a higher band, so the
alert system can escalate ("severity now RED: silent and not moving").

A case ends when the person has been back up for ``recover_s``, or when the
caller closes it (false alarm cancelled by the voice check).

Trackers often give a new id to someone who has just fallen (the box changes
shape). If the followed track disappears, the monitor adopts a new, unfollowed
track that appears close to where the person was last seen.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..vision.pose import Person
from .features import PoseState, body_height, fall_kinematics, motion_speed
from .model import BAND_RANK, SeverityModel, SeverityResult

DEFAULTS = {
    "pre_s": 3.0,  # seconds before the alarm that contain the fall itself
    "post_s": 1.5,  # keep measuring the fall this long after the alarm (an early alarm may fire mid-fall)
    "window_s": 5.0,  # "lying" and "motion" are measured over the last window_s seconds
    "recover_s": 5.0,  # upright this long = back up (case ends); shorter = a failed attempt to get up
    "relink_bh": 0.8,  # adopt a new track within this many body heights of the lost one
    "history_s": 6.0,  # per-track pose history kept for everyone
}

SCENE = -1  # whole-frame fall model: follow the largest person


@dataclass
class SeverityChange:
    key: int
    result: SeverityResult
    previous_band: str | None


@dataclass
class _Case:
    key: int  # alarm key (track id, or SCENE)
    track: int  # track currently followed
    t_detect: float
    zone: str
    body_h: float
    kin: dict
    last_t: float
    last_state: PoseState | None
    voice: str = "none"
    time_down: float = 0.0
    failed: int = 0
    up_since: float | None = None
    been_down: bool = False  # an "up" only counts as a get-up attempt after the person was down
    recent: deque = field(default_factory=deque)  # (t, upright, motion)
    band: str | None = None
    result: SeverityResult | None = None
    closed: bool = False


class SeverityMonitor:
    def __init__(self, model: SeverityModel, cfg: dict | None = None) -> None:
        self.model = model
        self.cfg = DEFAULTS | (cfg or {})
        self.history: dict[int, deque[PoseState]] = {}
        self.cases: dict[int, _Case] = {}
        self._seen_now: dict[int, PoseState] = {}

    # ------------------------------------------------------------------ input
    def observe(self, t: float, persons: list[Person]) -> None:
        """Store this frame's pose summary for every tracked person."""
        self._seen_now = {}
        for p in persons:
            if p.track_id < 0:
                continue
            s = PoseState.from_person(p, t)
            h = self.history.setdefault(p.track_id, deque())
            h.append(s)
            while h and t - h[0].t > self.cfg["history_s"]:
                h.popleft()
            self._seen_now[p.track_id] = s
        for k in [k for k, h in self.history.items() if t - h[-1].t > self.cfg["history_s"]]:
            del self.history[k]

    def start(self, key: int, t: float, zone: str = "none") -> bool:
        """Open a severity case for a new fall alarm (call after :meth:`observe` on the same frame)."""
        if key in self.cases and not self.cases[key].closed:
            return False
        track = key
        if key == SCENE:
            if not self._seen_now:
                return False
            track = max(self._seen_now, key=lambda k: self._seen_now[k].area)  # largest person, as in the voice check
        hist = [s for s in self.history.get(track, ()) if s.t >= t - self.cfg["pre_s"]]
        if not hist:
            return False
        c = _Case(key, track, t, zone, body_height(self.history[track]), {}, t, hist[-1])
        self._measure_fall(c)
        last_up = [s.t for s in hist if s.upright]
        c.time_down = t - last_up[-1] if last_up else t - hist[0].t  # the person went down before the alarm fired
        self.cases[key] = c
        return True

    def set_voice(self, key: int, intent: str) -> None:
        """Latest answer to "Are you okay?" (okay / help / unclear / silence)."""
        if key in self.cases:
            self.cases[key].voice = intent

    def close(self, key: int) -> None:
        if key in self.cases:
            self.cases[key].closed = True

    # ------------------------------------------------------------------ update
    def _relink(self, c: _Case) -> None:
        if c.track in self._seen_now or c.last_state is None:
            return
        followed = {x.track for x in self.cases.values() if not x.closed}
        free = [s for k, s in self._seen_now.items() if k not in followed]
        if not free:
            return
        d = [float(np.linalg.norm(s.center - c.last_state.center)) / c.body_h for s in free]
        i = int(np.argmin(d))
        if d[i] <= self.cfg["relink_bh"]:
            c.track = free[i].track_id

    def _measure_fall(self, c: _Case) -> None:
        """Drop speed / height / head speed from ``pre_s`` before the alarm up to now."""
        hist = [s for s in self.history.get(c.track, ()) if s.t >= c.t_detect - self.cfg["pre_s"]]
        if hist:
            c.kin = fall_kinematics([s.t for s in hist], [s.hip_y for s in hist], [s.head_y for s in hist], c.body_h)

    def _advance(self, c: _Case, t: float) -> None:
        cfg = self.cfg
        self._relink(c)
        if t <= c.t_detect + cfg["post_s"]:
            self._measure_fall(c)
        s = self._seen_now.get(c.track)
        prev = c.last_state
        upright = s.upright if s is not None else (prev.upright if prev is not None else False)  # unseen: assume unchanged
        if not upright:
            c.time_down += max(0.0, t - c.last_t)
        motion = motion_speed(prev, s, c.body_h) if (s is not None and prev is not None and s.t > prev.t) else None
        if upright:
            c.up_since = c.up_since if c.up_since is not None else t
            if t - c.up_since >= cfg["recover_s"]:
                c.closed = True
        else:
            if c.up_since is not None and c.been_down and t - c.up_since < cfg["recover_s"]:
                c.failed += 1
            c.up_since, c.been_down = None, True
        c.recent.append((t, upright, motion))
        while c.recent and t - c.recent[0][0] > cfg["window_s"]:
            c.recent.popleft()
        c.last_t = t
        if s is not None:
            c.last_state = s

    def raw_features(self, c: _Case) -> dict:
        ups = [u for _, u, _ in c.recent]
        motions = [m for _, _, m in c.recent if m is not None]
        return c.kin | {
            "lying": 1.0 - float(np.mean(ups)) if ups else 1.0,
            "motion": float(np.median(motions)) if motions else 0.0,
            "time_down_s": c.time_down,
            "failed_getups": c.failed,
            "zone": c.zone,
            "voice": c.voice,
        }

    def step(self, t: float) -> list[SeverityChange]:
        """Update every open case to time ``t``; return the cases whose band went up."""
        changes = []
        for c in self.cases.values():
            if c.closed:
                continue
            self._advance(c, t)
            c.result = self.model.predict(self.raw_features(c))
            settling = c.band is not None and t < c.t_detect + self.cfg["post_s"]  # fall still being measured
            if c.band is None or (not settling and BAND_RANK[c.result.band] > BAND_RANK[c.band]):
                changes.append(SeverityChange(c.key, c.result, c.band))
                c.band = c.result.band
        return changes

    # ------------------------------------------------------------------ output
    def result(self, key: int) -> SeverityResult | None:
        c = self.cases.get(key)
        return c.result if c else None

    @property
    def open_keys(self) -> set[int]:
        return {k for k, c in self.cases.items() if not c.closed}

    def by_track(self) -> dict[int, SeverityResult]:
        """Latest result per followed track (for drawing), open cases only."""
        return {c.track: c.result for c in self.cases.values() if not c.closed and c.result is not None}


def change_event(ch: SeverityChange, t: float, case_id: int | None) -> dict:
    """events.jsonl record for a severity band rise of an already alerted case."""
    r = ch.result
    return {"kind": "update", "case_id": case_id, "key": ch.key, "priority": "high" if r.band == "red" else "medium",
            "reason": f"severity rose to {r.band.upper()} ({r.score}): {r.reason}", "t": t} | r.to_dict()
