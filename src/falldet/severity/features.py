"""Severity features: how hard the fall was, what happened after it, and what the person said.

Everything is measured in **body heights** (bh) and seconds, so the numbers do
not depend on the camera resolution or how far away the person is.

Raw features (human units, used in the one-line reason):

==================  ======================================================  ============
name                meaning                                                 unit
==================  ======================================================  ============
``drop_speed``      fastest downward speed of the hips during the fall      bh / s
``drop_height``     how far the hips went down (standing -> floor ~ 0.5)    bh
``head_speed``      fastest downward speed of the head (possible head hit)  bh / s
``lying``           share of the last few seconds spent not upright         0..1
``motion``          median keypoint speed over the last few seconds         bh / s
``time_down_s``     time spent down since the fall                          s
``failed_getups``   times the person got up and went down again             count
``zone``            room zone of the fall (bathroom, floor, bed, ...)       name
``voice``           answer to "Are you okay?" (none/okay/unclear/help/      name
                    silence)
==================  ======================================================  ============

:func:`normalize` maps them to 0..1 where **higher always means more severe**,
which lets the learned model keep non-negative weights (see :mod:`.model`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..vision.pose import Person
from ..vision.posture import is_upright, torso_angle

FEATURES = (
    "drop_speed", "drop_height", "head_speed", "lying", "stillness", "time_down", "failed_getup",
    "zone_risk", "voice_distress", "voice_silence", "still_lying", "unresponsive",
)

ZONE_RISK = {"bathroom": 1.0, "floor": 0.6, "door": 0.6, "none": 0.5, "other": 0.5, "chair": 0.3, "bed": 0.1}
VOICE_DISTRESS = {"okay": 0.0, "none": 0.3, "unclear": 0.6, "silence": 0.6, "help": 1.0}

HEAD_KPTS, HIP_KPTS = (0, 1, 2, 3, 4), (11, 12)


@dataclass
class PoseState:
    """What the severity code needs from one person in one frame (no pixels)."""

    t: float
    track_id: int
    hip_y: float  # px, image y grows downwards
    head_y: float
    height: float  # box height, px
    area: float  # box area, px^2
    center: np.ndarray  # box centre, px
    upright: bool
    angle: float | None
    kpts: np.ndarray | None  # (17, 3) px + confidence

    @classmethod
    def from_person(cls, p: Person, t: float, min_conf: float = 0.3) -> PoseState:
        x1, y1, x2, y2 = (float(v) for v in p.box)
        k = p.keypoints

        def mean_y(idx: Sequence[int], fallback: float) -> float:
            if k is None:
                return fallback
            ok = [k[i, 1] for i in idx if k[i, 2] >= min_conf]
            return float(np.mean(ok)) if ok else fallback

        return cls(t, p.track_id, mean_y(HIP_KPTS, (y1 + y2) / 2), mean_y(HEAD_KPTS, y1), y2 - y1, (x2 - x1) * (y2 - y1),
                   np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32), is_upright(p), torso_angle(p, min_conf),
                   None if k is None else np.asarray(k, np.float32))


def body_height(states: Sequence[PoseState]) -> float:
    """Standing height in px: tallest upright box seen, else the tallest box (lying people are short)."""
    up = [s.height for s in states if s.upright]
    return float(max(up or [s.height for s in states] or [1.0]))


def peak_down_speed(t: np.ndarray, y: np.ndarray, span_s: float = 0.2) -> float:
    """Largest downward speed (px/s) measured over at least ``span_s``: robust to frame rate and jitter."""
    best = 0.0
    j = 0
    for i in range(len(t)):
        j = max(j, i + 1)
        while j < len(t) and t[j] - t[i] < span_s:
            j += 1
        if j >= len(t):
            break
        best = max(best, (y[j] - y[i]) / (t[j] - t[i]))
    return best


def fall_kinematics(t: Sequence[float], hip_y: Sequence[float], head_y: Sequence[float], body_h: float) -> dict:
    """``drop_speed``, ``drop_height``, ``head_speed`` from the seconds around the fall (one person).

    Works on live track histories and on cached dataset keypoints alike.
    """
    t, hip, head = (np.asarray(a, np.float64) for a in (t, hip_y, head_y))
    if len(t) < 3 or body_h <= 0:
        return {"drop_speed": 0.0, "drop_height": 0.0, "head_speed": 0.0}
    end = hip[t >= t[-1] - 0.5]
    lowest = float(np.median(end))  # where the hips ended up
    top = float(hip[: int(np.argmax(hip)) + 1].min())  # highest hip position before they reached the lowest point
    return {
        "drop_speed": peak_down_speed(t, hip) / body_h,
        "drop_height": max(0.0, lowest - top) / body_h,
        "head_speed": peak_down_speed(t, head) / body_h,
    }


def motion_speed(a: PoseState, b: PoseState, body_h: float, min_conf: float = 0.3) -> float:
    """Median keypoint speed between two states of the same person (body heights / s)."""
    dt = max(1e-3, b.t - a.t)
    if a.kpts is not None and b.kpts is not None:
        ok = (a.kpts[:, 2] >= min_conf) & (b.kpts[:, 2] >= min_conf)
        if ok.sum() >= 3:
            d = np.linalg.norm(b.kpts[ok, :2] - a.kpts[ok, :2], axis=1)
            return float(np.median(d)) / dt / body_h
    return float(np.linalg.norm(b.center - a.center)) / dt / body_h


def _clip(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def normalize(raw: dict, zone_risk: dict | None = None) -> dict[str, float]:
    """Raw features -> 0..1 model inputs (higher = more severe), including the two interaction terms."""
    zr = ZONE_RISK | (zone_risk or {})
    f = {
        "drop_speed": _clip((raw.get("drop_speed", 0.0) - 0.5) / 2.5),  # sitting down ~0.5 bh/s, hard fall ~3
        "drop_height": _clip(raw.get("drop_height", 0.0) / 0.5),  # standing -> floor moves the hips ~0.5 bh
        "head_speed": _clip((raw.get("head_speed", 0.0) - 0.5) / 3.0),
        "lying": _clip(raw.get("lying", 0.0)),
        "stillness": _clip(1.0 - raw.get("motion", 0.3) / 0.3),  # < 0.3 bh/s of keypoint motion counts as moving
        # log scale: 10 s -> 0.17, 1 min -> 0.47, 2 min -> 0.62, 5 min -> 0.84, 10 min -> 1
        "time_down": _clip(np.log1p(raw.get("time_down_s", 0.0) / 10.0) / np.log1p(60.0)),
        "failed_getup": _clip(raw.get("failed_getups", 0) / 2.0),
        "zone_risk": _clip(zr.get(raw.get("zone", "none"), zr["none"])),
        "voice_distress": VOICE_DISTRESS.get(raw.get("voice", "none"), VOICE_DISTRESS["none"]),
        "voice_silence": 1.0 if raw.get("voice") == "silence" else 0.0,
    }
    f["still_lying"] = f["stillness"] * f["lying"]
    f["unresponsive"] = f["voice_silence"] * f["stillness"]
    return f


def vector(f: dict[str, float]) -> np.ndarray:
    return np.array([f[k] for k in FEATURES], np.float64)


def _mmss(s: float) -> str:
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


REASON_GROUPS = {  # features that explain the same thing are summed before picking the reason
    "impact": ("drop_speed", "drop_height", "head_speed"),
    "posture": ("lying", "stillness", "still_lying"),
    "time": ("time_down",),
    "getup": ("failed_getup",),
    "zone": ("zone_risk",),
    "response": ("voice_distress", "voice_silence", "unresponsive"),
}


def phrase(group: str, raw: dict, f: dict[str, float]) -> str:
    """Short human phrase for one reason group (used for the one-line reason)."""
    if group == "impact":
        return "head went down fast (possible head strike)" if f["head_speed"] >= 0.6 else "hard, fast fall"
    if group == "posture":
        return "lying still" if f["stillness"] >= 0.6 else "lying down"
    if group == "time":
        return f"down for {_mmss(raw.get('time_down_s', 0.0))}"
    if group == "getup":
        return f"tried to get up {raw.get('failed_getups', 0)}x and could not"
    if group == "zone":
        zone = raw.get("zone", "none")
        return {"floor": "fell on the open floor", "door": "fell at the door", "bed": "fell by the bed",
                "chair": "fell by the chair", "none": "fell outside the marked zones"}.get(zone, f"fell in the {zone}")
    voice = raw.get("voice", "none")
    if voice == "silence":
        return "silent and not moving (may be unconscious)" if f["stillness"] >= 0.6 else "no answer to 'Are you okay?'"
    return {"help": "asked for help", "unclear": "answer not understood", "okay": "said okay"}.get(voice, "no answer yet")
