"""Pre-fall warning: spot a loss of balance in the second **before** a fall.

A fall alarm (steps 3-5) fires once the person is already on the floor. Many
falls start with a visible loss of balance: the body leans out over the feet,
the trunk tips quickly, or the knees buckle. Seeing that early gives staff a
few seconds, and it flags near-falls (person caught themselves) that nobody
would otherwise record. Near-falls also feed the fall-risk score.

Signals per tracked person, all in body heights (bh) or degrees, from keypoints only:

=============  ===========================================================  ==============
signal         meaning                                                      warn at
=============  ===========================================================  ==============
lean           hips this far sideways from the ankles while upright         0.25 bh
tip            trunk angle changing this fast while still upright-ish       120 deg/s
buckle         hips dropping this fast while upright                        0.8 bh/s
=============  ===========================================================  ==============

A lean must hold for ``hold_s`` (0.25 s), a tip or buckle for ``fast_hold_s``
(0.1 s, they are short by nature; speeds are measured over 0.2 s anyway), so one
bad keypoint frame does not warn; then that person gets no new warning for ``cooldown_s``.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..severity.features import PoseState, body_height
from .events import UNSTEADY, RiskEvent

ANKLES, HIPS = (15, 16), (11, 12)

DEFAULTS = {
    "lean_bh": 0.25,
    "tip_deg_s": 120.0,
    "buckle_bh_s": 0.8,
    "hold_s": 0.25,  # lean must last this long
    "fast_hold_s": 0.1,  # tip / buckle are short by nature
    "cooldown_s": 10.0,
    "history_s": 3.0,
    "max_angle": 60.0,  # only while the trunk is still within 60 deg of vertical: after that it is a fall, not a wobble
    "min_conf": 0.3,
}

REASONS = {"lean": "leaning out over the feet", "tip": "trunk tipping fast", "buckle": "knees buckling (sudden drop)"}


def _mid(k: np.ndarray | None, idx: tuple[int, ...], min_conf: float) -> np.ndarray | None:
    if k is None:
        return None
    ok = [k[i, :2] for i in idx if k[i, 2] >= min_conf]
    return np.mean(ok, 0) if ok else None


class InstabilityDetector:
    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = DEFAULTS | (cfg or {})
        self.history: dict[int, deque[PoseState]] = {}
        self.since: dict[int, float] = {}  # track -> time the current unstable run started
        self.last_warn: dict[int, float] = {}

    def signals(self, h: list[PoseState]) -> dict[str, float]:
        """Current lean / tip / buckle values for one track history (newest last)."""
        cfg, s = self.cfg, h[-1]
        bh = body_height(h)
        out = {"lean": 0.0, "tip": 0.0, "buckle": 0.0}
        hip, ank = _mid(s.kpts, HIPS, cfg["min_conf"]), _mid(s.kpts, ANKLES, cfg["min_conf"])
        if s.upright and hip is not None and ank is not None:
            out["lean"] = abs(float(hip[0] - ank[0])) / bh
        past = [p for p in h if s.t - p.t >= 0.2]
        if past:
            p = past[-1]
            dt = s.t - p.t
            if s.angle is not None and p.angle is not None and s.angle <= cfg["max_angle"]:
                out["tip"] = max(0.0, s.angle - p.angle) / dt
            if p.upright:
                out["buckle"] = max(0.0, s.hip_y - p.hip_y) / dt / bh
        return out

    def update(self, t: float, states: dict[int, PoseState]) -> list[RiskEvent]:
        cfg, warnings = self.cfg, []
        for k, s in states.items():
            h = self.history.setdefault(k, deque())
            h.append(s)
            while h and t - h[0].t > cfg["history_s"]:
                h.popleft()
            sig = self.signals(list(h))
            over = [n for n, lim in (("lean", cfg["lean_bh"]), ("tip", cfg["tip_deg_s"]), ("buckle", cfg["buckle_bh_s"]))
                    if sig[n] >= lim]
            if not over:
                self.since.pop(k, None)
                continue
            start = self.since.setdefault(k, t)
            hold = cfg["hold_s"] if over == ["lean"] else cfg["fast_hold_s"]
            if t - start >= hold and t - self.last_warn.get(k, float("-inf")) >= cfg["cooldown_s"]:
                self.last_warn[k] = t
                reason = "unsteady: " + " and ".join(REASONS[n] for n in over)
                warnings.append(RiskEvent(UNSTEADY, k, t, "medium", reason, {"signals": {n: round(v, 3) for n, v in sig.items()}}))
        for k in [k for k, h in self.history.items() if t - h[-1].t > cfg["history_s"]]:
            for d in (self.history, self.since, self.last_warn):
                d.pop(k, None)
        return warnings
